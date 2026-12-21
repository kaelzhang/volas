//! Typed cache transitions (`CacheInstall`, `CacheAdvance`, `CacheRebind`, `CacheChange`)
//! staged through [`super::transaction::FrameTransaction`].

use std::sync::Arc;

use volas_compute::IndicatorOptions;
use volas_core::budget::{LeaseBag, MemoryBudget};
use volas_core::{Column, VolasError};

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

fn admit_column_leases(col: &Column, budget: &MemoryBudget, role: &'static str) -> volas_core::Result<LeaseBag> {
    let mut owners = Vec::new();
    col.collect_owners(&mut owners)?;
    LeaseBag::admit_owners(owners, budget, role)
}

impl LiveFrame {
    pub(super) fn apply_cache_change(
        &mut self,
        name: &str,
        change: CacheChange,
        budget: &MemoryBudget,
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
        budget: &MemoryBudget,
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

        let val_leases = admit_column_leases(&values, budget, "installed cache column")?;
        let mut res = budget.try_reserve(0, "installed cache anchors")?;
        let history = Anchors::from_checkpoints(anchors, &mut res)?;
        drop(res);

        self.frame.set_column_funded(name, values, budget)?;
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
        meta.note_written(
            &self.frame.columns()[pos],
            self.origin,
            0,
            self.frame.height(),
        );
        self.computed.try_insert(Arc::from(name), meta, budget)?;
        self.column_leases.set(name, val_leases);
        self.refresh_first_computed();
        Ok(true)
    }

    fn stage_advance(
        &mut self,
        name: &str,
        advance: CacheAdvance,
        budget: &MemoryBudget,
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
        let mut res = budget.try_reserve(0, "cache advance join")?;
        let existing = &self.frame.columns()[pos];
        let next_col = if from == 0 && end_rel == height {
            tail
        } else if end_rel == height {
            let joined = Column::join_segments_funded(
                &[(existing, 0, from), (&tail, 0, tail.len())],
                0,
                &mut res,
            )?;
            drop(tail);
            joined
        } else {
            let joined = Column::join_segments_funded(
                &[
                    (existing, 0, from),
                    (&tail, 0, tail.len()),
                    (existing, end_rel, height),
                ],
                0,
                &mut res,
            )?;
            drop(tail);
            joined
        };
        let next_leases = admit_column_leases(&next_col, budget, "cache advance column")?;
        let meta = self.computed.get_mut(name).expect("checked above");
        if replace_anchors {
            meta.anchors = Anchors::from_checkpoints(anchors, &mut res)?;
        } else {
            meta.anchors.merge_in(anchors, &mut res)?;
        }
        drop(res);
        self.frame.replace_column_at(pos, next_col)?;
        meta.since = since;
        meta.valid_rows = end_rel;
        meta.attach_endpoints(state, state_before_last);
        if let Some(pending) = pending {
            meta.pending = pending;
        }
        meta.lost = None;
        meta.note_written(&self.frame.columns()[pos], self.origin, from, end_rel);
        self.column_leases.set(name, next_leases);
        Ok(true)
    }

    fn stage_rebind(
        &mut self,
        name: &str,
        rebind: CacheRebind,
        budget: &MemoryBudget,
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
        let val_leases = admit_column_leases(&values, budget, "cache rebind column")?;
        let mut res = budget.try_reserve(0, "cache rebind anchors")?;
        let history = Anchors::from_checkpoints(anchors, &mut res)?;
        drop(res);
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
                return Err(
                    VolasError::Value("empty column cannot carry endpoint state".into()).into(),
                );
            }
            check(s, b, end)?;
        }
        if let Some((s, b)) = state_before_last {
            if valid_rows < 2 || state.is_none() {
                return Err(VolasError::Value(
                    "penultimate state requires at least two valid rows".into(),
                )
                .into());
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

#[cfg(test)]
mod tests {
    use super::*;
    use volas_core::DataFrame;

    #[test]
    fn stage_advance_partial_tail_admits_next_col_not_dropped_tail() {
        let mut origin = MemoryBudget::tracked_with_quantum(1);
        let init = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])],
            None,
        )
        .unwrap();
        let mut live = LiveFrame::new_in_budget(init, &mut origin).unwrap();
        let ast = (*crate::parse("ma:2@close").unwrap()).clone();
        live.install_computed("ma:2@close", ast, IndicatorOptions::default(), &mut origin)
            .unwrap();
        let more = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![5.0, 6.0, 7.0, 8.0])],
            None,
        )
        .unwrap();
        live.append_rows(&more, &mut origin).unwrap();

        // Untracked tail (foreign to `serving`) with `from > 0`: `stage_advance`
        // joins into a new `next_col` on `serving` and drops `tail`, so `serving`
        // must NOT retain a dead serving lease for the dropped `tail`.
        let serving = MemoryBudget::tracked_with_quantum(1);
        let binding_key = Arc::<str>::from(live.computed_binding_key("ma:2@close").unwrap());
        let tail = Column::f64(vec![4.5, 5.5, 6.5, 7.5]);
        let tail_bytes = (tail.len() * std::mem::size_of::<f64>()) as u64;
        let advance = CacheAdvance {
            from: 4,
            tail,
            binding_key,
            since: 0,
            state: None,
            state_before_last: None,
            anchors: Vec::new(),
            pending: None,
            replace_anchors: false,
        };
        assert!(live
            .stage_advance("ma:2@close", advance, &serving)
            .unwrap());

        let mut next_owners = Vec::new();
        live.frame()
            .column("ma:2@close")
            .unwrap()
            .collect_owners(&mut next_owners)
            .unwrap();
        let next_col_bytes: u64 = next_owners.iter().map(|d| d.chargeable_bytes).sum();
        assert_eq!(
            serving.report().reserved_bytes,
            next_col_bytes,
            "dropped tail ({tail_bytes} B) leaked a dead serving lease on stage_advance"
        );
        drop(live);
        assert_eq!(serving.report().reserved_bytes, 0);
        assert_eq!(origin.report().reserved_bytes, 0);
    }
}
