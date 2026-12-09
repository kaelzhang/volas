//! Contiguous row-selection and tail-compaction plans for [`DataFrame`].

use std::sync::Arc;

use crate::column::{Column, ColumnData};
use crate::error::{Result, VolasError};
use crate::seeded_hash::SeededHashMap;

use super::derive::{CompactionCheckpoint, Replay};
use super::{CheckpointPhase, CheckpointRef, ComputedMeta, DataFrame, ANCHOR_SPACING};

struct HistoryPoint {
    checkpoint: CheckpointRef,
    raw_rows: usize,
}

enum NearbyHistory {
    Point(HistoryPoint),
    Start,
}

impl DataFrame {
    /// The rows `[start, end)` as a continuation of this frame's series (see `derive`
    /// docs): every cached column stays cached; a recursion's end states are recovered
    /// lazily through `Replay::continuation` when the column first continues.
    ///
    /// The rows are a **value copy**, not a view into this frame's buffers: a selection is
    /// an independent frame, so selecting the recent tail of a long history does not pin
    /// the whole history alive. What it keeps of the rows before it is bounded by its
    /// cached columns' reach (the lead).
    pub fn rows(&self, start: usize, end: usize, replay: &dyn Replay) -> Result<DataFrame> {
        self.copied_rows(start, end, replay, false)
    }

    /// Metadata and bounded history follow one derivation rule. Read-mostly row
    /// copies pool their values; a live retention owns each mutable float column
    /// directly, so the next append never copies that pool out again.
    fn copied_rows(&self, start: usize, end: usize, replay: &dyn Replay, live: bool) -> Result<DataFrame> {
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        let kept = end - start;
        let spare = if live { kept } else { 0 };
        let col_index_bytes = self.slice_footprint(start, end, spare, false);
        let mut budget = crate::MemoryBudget::host_default();
        budget.check_transient(kept, col_index_bytes, "frame slice bytes")?;
        let computed = self.continued_columns(start, end, replay)?;
        let use_float_slab = !live
            && end > start
            && self.width() > 1
            && self.columns.iter().all(|c| matches!(c, Column { data: ColumnData::F64(_, valid) } if !valid.has_nulls()));
        let mut mat = crate::MaterializationPlan::new("frame slice bytes", kept);
        let index_slot = mat.push(
            self.index.slice_buffer_kind(start, end),
            crate::SharingMode::Owned,
            crate::Lifetime::Persistent,
        );
        if use_float_slab {
            let rows = end - start;
            let lead_rows = self.copied_slab_lead_rows(start, &computed);
            let raw = self.width() - computed.len();
            let total = rows
                .checked_mul(self.width())
                .and_then(|v| lead_rows.checked_mul(raw).and_then(|l| v.checked_add(l)))
                .ok_or_else(|| crate::materialization::reservation_error(rows, "float slab values"))?;
            let slab_slot = mat.push(
                crate::BufferKind::RawWords {
                    count: total,
                    elem_bytes: std::mem::size_of::<f64>(),
                },
                crate::SharingMode::Owned,
                crate::Lifetime::Persistent,
            );
            let lead_plan = if lead_rows == 0 {
                Some(self.plan_lead_before(start, &computed, &mut mat)?)
            } else {
                None
            };
            let planned_lead = lead_plan.as_ref().map_or(lead_rows, super::lead::LeadBeforePlan::rows);
            let source = self.source_for_selection(&computed, self.origin + start, kept, planned_lead, &mut budget)?;
            let mut admitted = mat.admit(&mut budget)?;
            let (columns, copied_lead) = if lead_rows > 0 && self.first_computed == Some(raw) {
                let (cols, lead) = self.copy_float_prefix_rows_admitted(
                    start..end,
                    raw,
                    lead_rows,
                    total,
                    &mut admitted,
                    slab_slot,
                )?;
                (cols, Some(lead))
            } else {
                let mut values = admitted.alloc_vec::<f64>(slab_slot, total)?;
                for col in &self.columns {
                    values.extend_from_slice(&col.as_f64().expect("checked floats")[start..end]);
                }
                let (owner, lead) = self.finish_copied_slab_lead(start, &computed, lead_rows, values);
                let cols = self
                    .columns
                    .iter()
                    .enumerate()
                    .map(|(i, col)| {
                        let range = i * rows..(i + 1) * rows;
                        let buffer = crate::buffer::Buffer::from_shared_known_range(
                            Arc::clone(&owner),
                            range,
                            col.known_has_nan() == Some(false),
                            col.known_input_fact(),
                        )
                        .expect("copied slab range");
                        Column { data: ColumnData::F64(buffer, crate::Validity::dense()) }
                    })
                    .collect();
                (cols, lead)
            };
            let index = self.index.try_slice_admitted(start, end, &mut admitted, index_slot)?;
            let lead = match copied_lead {
                Some(lead) => Some(lead),
                None => self.execute_lead_before(
                    lead_plan.expect("lead planned when slab carries no lead"),
                    &computed,
                    &mut admitted,
                )?,
            };
            admitted.finish();
            let mut df = self.same_schema_from_source(columns, index, self.origin + start, source);
            df.stale_by = self.stale_by;
            df.replace_computed(computed);
            df.lead = lead;
            df.first_computed = self.first_computed;
            #[cfg(debug_assertions)]
            df.debug_check();
            return Ok(df);
        }
        let first_col_slot = mat.next_slot();
        let reserve_validity = |pos: usize| {
            spare != 0 && computed.contains_key(self.names[pos].as_str())
                && matches!(self.columns[pos].dtype(), crate::DType::F32 | crate::DType::F64)
        };
        for (pos, c) in self.columns.iter().enumerate() {
            let kind = if reserve_validity(pos) {
                let capacity = kept.saturating_add(spare);
                let values = if c.dtype() == crate::DType::F64 {
                    crate::Buffer::<f64>::live_slice_bytes(capacity)
                } else {
                    crate::Buffer::<f32>::live_slice_bytes(capacity)
                };
                crate::BufferKind::Overhead {
                    bytes: values + crate::Validity::live_slice_bytes(kept, spare),
                }
            } else {
                c.slice_buffer_kind(start, end, spare)
            };
            mat.push(
                kind,
                crate::SharingMode::Owned,
                crate::Lifetime::Persistent,
            );
        }
        let lead_plan = self.plan_lead_before(start, &computed, &mut mat)?;
        let source = self.source_for_selection(&computed, self.origin + start, kept, lead_plan.rows(), &mut budget)?;
        let source = if live { source.with_live_tail() } else { source };
        let mut admitted = mat.admit(&mut budget)?;
        let columns: Vec<Column> = self
            .columns
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let slot = first_col_slot.offset(i);
                if reserve_validity(i) {
                    c.slice_cached_float_admitted(start, end, spare, &mut admitted, slot)
                } else {
                    c.slice_with_spare_admitted(start, end, spare, &mut admitted, slot)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let index = self.index.try_slice_admitted(start, end, &mut admitted, index_slot)?;
        let lead = self.execute_lead_before(lead_plan, &computed, &mut admitted)?;
        admitted.finish();
        let mut df = self.same_schema_from_source(columns, index, self.origin + start, source);
        df.stale_by = self.stale_by;
        df.replace_computed(computed);
        df.lead = lead;
        df.first_computed = self.first_computed;
        #[cfg(debug_assertions)]
        df.debug_check();
        Ok(df)
    }

    fn continued_columns(
        &self,
        start: usize,
        end: usize,
        replay: &dyn Replay,
    ) -> Result<SeededHashMap<Arc<str>, ComputedMeta>> {
        self.continued_columns_with(start, end, replay, Vec::new())
    }

    fn continued_columns_with(
        &self,
        start: usize,
        end: usize,
        replay: &dyn Replay,
        checkpoints: Vec<(String, CompactionCheckpoint)>,
    ) -> Result<SeededHashMap<Arc<str>, ComputedMeta>> {
        let mut staged = if checkpoints.is_empty() {
            None
        } else {
            let mut map = SeededHashMap::default();
            crate::reserve_row_storage(checkpoints.len(), "compaction checkpoints", |n| map.try_reserve(n))?;
            for (name, update) in checkpoints {
                map.insert(name, update);
            }
            Some(map)
        };
        let mut computed = SeededHashMap::default();
        if !self.computed.is_empty() {
            crate::reserve_row_storage(self.computed.len(), "computed metadata", |n| computed.try_reserve(n))?;
        }
        for (name, meta) in &self.computed {
            let update = staged.as_mut().and_then(|map| map.remove(name.as_ref()));
            let continued = self.continued_with(name, meta, start, end, replay, update)?;
            computed.insert(name.clone(), continued);
        }
        Ok(computed)
    }

    /// The last `rows` rows, as a bounded window keeps them when it drops its older ones:
    /// the contiguous selection ending at the last row. End states follow the
    /// last valid rows, and replay can seal a boundary when needed.
    pub fn retain_tail(&self, rows: usize, replay: &dyn Replay) -> Result<DataFrame> {
        self.copied_rows(self.height.saturating_sub(rows), self.height, replay, true)
    }

    /// Drop older live rows, reusing uniquely owned column capacity.
    #[doc(hidden)]
    pub fn compact_tail(&mut self, rows: usize, replay: &dyn Replay) -> Result<()> {
        self.compact_tail_with_checkpoints(rows, replay, Vec::new())
    }

    /// Drop older live rows while atomically applying staged checkpoint updates.
    /// Every admission check and allocation completes before any column or frame
    /// metadata is mutated, so an error leaves the frame unchanged.
    #[doc(hidden)]
    pub fn compact_tail_with_checkpoints(
        &mut self,
        rows: usize,
        replay: &dyn Replay,
        checkpoints: Vec<(String, CompactionCheckpoint)>,
    ) -> Result<()> {
        let end = self.height;
        let start = end.saturating_sub(rows);
        if start == 0 {
            return Ok(());
        }
        let kept = end - start;
        let col_index_bytes = self.slice_footprint(start, end, kept, true);
        let mut budget = crate::MemoryBudget::host_default();
        budget.check_transient(kept, col_index_bytes, "frame slice bytes")?;
        // Fast zero-allocation path when every column compacts in place, the index
        // needs no buffer copy, and no computed/checkpoint metadata exists.
        if col_index_bytes == 0
            && self.computed.is_empty()
            && checkpoints.is_empty()
            && self.lead.is_none()
            && self.columns.iter().all(|c| c.can_compact_in_place(start, end, kept))
        {
            let source = self.source_for_selection(&self.computed, self.origin + start, kept, 0, &mut budget)?;
            let index = self.index.try_slice(start, end)?;
            for column in &mut self.columns {
                column.compact_in_place(start, end);
            }
            match Arc::get_mut(&mut self.index) {
                Some(current) => *current = index,
                None => self.index = Arc::new(index),
            }
            self.height = kept;
            self.origin += start;
            self.source = source.with_live_tail();
            #[cfg(debug_assertions)]
            self.debug_check();
            return Ok(());
        }
        let computed = self.continued_columns_with(start, end, replay, checkpoints)?;
        let mut mat = crate::MaterializationPlan::new("frame slice bytes", kept);
        let index_slot = mat.push(
            self.index.slice_buffer_kind(start, end),
            crate::SharingMode::Owned,
            crate::Lifetime::Persistent,
        );
        let lead_plan = self.plan_lead_before(start, &computed, &mut mat)?;
        let source = self.source_for_selection(&computed, self.origin + start, kept, lead_plan.rows(), &mut budget)?;
        let first_col_slot = mat.next_slot();
        for (pos, column) in self.columns.iter().enumerate() {
            if !lead_plan.shares_column(pos, self, &computed) && column.can_compact_in_place(start, end, kept) {
                mat.push(
                    crate::BufferKind::Overhead { bytes: 0 },
                    crate::SharingMode::ZeroCopy,
                    crate::Lifetime::Persistent,
                );
            } else {
                mat.push(
                    column.slice_buffer_kind(start, end, kept),
                    crate::SharingMode::Owned,
                    crate::Lifetime::Persistent,
                );
            }
        }
        let mut admitted = mat.admit(&mut budget)?;
        let lead = self.execute_lead_before(lead_plan, &computed, &mut admitted)?;
        let index = self.index.try_slice_admitted(start, end, &mut admitted, index_slot)?;
        let mut replacements: Vec<(usize, Column)> = Vec::new();
        for (pos, column) in self.columns.iter().enumerate() {
            if let Some(replacement) =
                column.prepare_compact_admitted(start, end, kept, &mut admitted, first_col_slot.offset(pos))?
            {
                crate::reserve_row_storage(1, "compacted columns", |n| replacements.try_reserve(n))?;
                replacements.push((pos, replacement));
            }
        }
        admitted.finish();
        // Commit phase: every fallible allocation has succeeded; nothing below can fail.
        let mut next_replacement = replacements.into_iter().peekable();
        for (pos, column) in self.columns.iter_mut().enumerate() {
            if let Some((_, replacement)) = next_replacement.next_if(|&(idx, _)| idx == pos) {
                *column = replacement;
            } else {
                column.compact_in_place(start, end);
            }
        }
        match Arc::get_mut(&mut self.index) {
            Some(current) => *current = index,
            None => self.index = Arc::new(index),
        }
        self.replace_computed(computed);
        self.lead = lead;
        self.height = kept;
        self.origin += start;
        self.source = source.with_live_tail();
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
    }

    pub(super) fn source_for_selection(
        &self, computed: &SeededHashMap<Arc<str>, ComputedMeta>, origin: usize, height: usize, lead: usize,
        budget: &mut crate::MemoryBudget,
    ) -> Result<super::generation::SourceDirectory> {
        let hidden = computed.values().flat_map(|meta| meta.checkpoint.iter().chain(&meta.pending))
            .map(|point| point.source_rows());
        self.source.select(origin - lead..origin + height, hidden, budget)
    }

    /// Cached column `name` (`meta`) as the selection `[start, end)` of this frame keeps
    /// it: its valid rows, its states as of its last valid row there (this frame's, when
    /// it is the same row), and the nearest point of its history before the rows it holds.
    fn continued_with(
        &self,
        name: &str,
        meta: &ComputedMeta,
        start: usize,
        end: usize,
        replay: &dyn Replay,
        update: Option<CompactionCheckpoint>,
    ) -> Result<ComputedMeta> {
        let capture_failed = matches!(&update, Some(CompactionCheckpoint::Set(Err(_))));
        let (override_cp, clear_pending, override_lost) = match update {
            None => (None, false, None),
            Some(CompactionCheckpoint::PromotePending { at }) => {
                match meta.pending.as_ref().filter(|p| p.position() == at) {
                    Some(promoted) => {
                        self.validate_checkpoint(meta, promoted)?;
                        (Some(Some(promoted.clone())), true, Some(None))
                    }
                    None => (None, false, None),
                }
            }
            Some(CompactionCheckpoint::Set(Ok(cp))) => {
                self.validate_checkpoint(meta, &cp)?;
                let replaces_pending = meta.pending.as_ref()
                    .is_some_and(|pending| pending.position() == cp.at);
                (Some(Some(CheckpointRef::try_from(cp)?)), replaces_pending, Some(None))
            }
            Some(CompactionCheckpoint::Set(Err(why))) => (Some(None), false, Some(why)),
        };
        let effective_cp: Option<&CheckpointRef> = match &override_cp {
            Some(cp) => cp.as_ref(),
            None => meta.checkpoint.as_ref(),
        };
        let first = self.origin + start;
        let held_end = self.origin + end;
        let valid = meta.valid_rows.saturating_sub(start).min(end - start);
        let last = first + valid; // one past the selection's last valid row
        let own = self.computed_state_binding(name, false).is_some()
            && meta.resume_ready(self.origin) && self.origin + meta.valid_rows == last && valid > 0;
        // a checkpoint is replayed from over the rows after it: kept when the selection
        // holds them (its rows, whatever its output cursor says)
        let covers = |at: usize| (first..=held_end).contains(&(at + 1));
        let effective_cp = effective_cp.filter(|point| self.validate_checkpoint(meta, point).is_ok());
        let kept = match effective_cp.filter(|cp| covers(cp.position())) {
            Some(point) => self.retained_history_point(meta, point.clone(), replay)?,
            None => None,
        };
        // a recursion carried by its state whose history starts before the selection: what
        // every recompute of its rows replays from — the nearest point of its history
        // before the selection (a checkpoint of this frame's, one of its anchors, or the
        // history's start), kept with the raw rows it needs in the lead, when it is within
        // `ANCHOR_SPACING` rows; else its checkpoint at the selection's boundary, replayed
        // now (forming the anchors it passes)
        let carried = meta.reach.history.recursive() && meta.since < first;
        // A staged failure already resolved this boundary. The retained anchors
        // and endpoints are still checked, but capturing the boundary again can
        // propagate the same calculation error out of an otherwise valid drop.
        let boundary_needed = carried && kept.is_none() && !capture_failed;
        let anchor_end = last.min(held_end.saturating_sub(1));
        let (mut anchors, nearest) = meta.anchors.selection(
            first, anchor_end, boundary_needed.then(|| first - 1),
        )?;
        let history = if boundary_needed {
            match self.nearest_history(meta, effective_cp, first, nearest, replay)? {
                Some(NearbyHistory::Point(point)) => Some(point),
                Some(NearbyHistory::Start) => None,
                None => {
                    let boundary = match replay.boundary(self, name, start)? {
                        Some(point) => {
                            self.validate_checkpoint(meta, &point)?;
                            self.retained_history_point(meta, CheckpointRef::try_from(point)?, replay)?
                        }
                        None => None,
                    };
                    // Replay may publish new anchors on the selected rows.
                    anchors = meta.anchors.bounded(first, anchor_end)?;
                    boundary
                }
            }
        } else {
            kept
        };
        // the states as of its last valid row: this frame's when it is the same row; else
        // none — a continuation of the column computes them from what the selection keeps
        let (state, before) = match own {
            true => (meta.state.clone(), meta.state_before_last.clone()),
            false => (None, None),
        };
        // the state before describes the row before the last, which must be held (the
        // boundary checkpoint stands for the row before the first)
        let before = before.filter(|_| state.is_some() && last - 1 > first);
        let state_bindings = meta.state_bindings.clone().filter(|_| state.is_some());
        let checkpoint_raw_rows = history.as_ref().map_or(0, |point| point.raw_rows);
        let checkpoint = self.selection_point(history.map(|point| point.checkpoint), held_end, end > start)?;
        let pending = if clear_pending {
            None
        } else {
            let point = meta.pending.as_ref().filter(|point| {
                covers(point.position()) && self.validate_checkpoint(meta, point).is_ok()
            }).cloned();
            self.selection_point(point, held_end, end > start)?
        };
        Ok(ComputedMeta {
            directive: Arc::clone(&meta.directive),
            reach: meta.reach,
            options: meta.options,
            binding_key: meta.binding_key.clone(),
            state_bindings,
            valid_rows: valid,
            state,
            state_before_last: before,
            since: meta.since,
            checkpoint,
            checkpoint_raw_rows,
            anchors,
            pending,
            lost: match override_lost {
                Some(lost) => lost,
                None => meta.lost.clone(),
            },
            first_present: meta.first_present_before(held_end),
        })
    }

    pub(super) fn selection_point(
        &self, point: Option<CheckpointRef>, end: usize, has_rows: bool,
    ) -> Result<Option<CheckpointRef>> {
        let Some(point) = point else { return Ok(None); };
        let phase = if has_rows && point.binding().covered.end == end { CheckpointPhase::Forming } else { CheckpointPhase::Closed };
        if point.binding().phase == phase { return Ok(Some(point)); }
        let mut point = point.into_owned()?;
        point.set_phase(phase)?;
        Ok(Some(CheckpointRef::try_from(point)?))
    }

    /// The nearest recoverable point of the history within `ANCHOR_SPACING` rows of
    /// `first`, or the history's start when that is held and nearby.
    fn nearest_history(
        &self,
        meta: &ComputedMeta,
        checkpoint: Option<&CheckpointRef>,
        first: usize,
        mut anchor: Option<CheckpointRef>,
        replay: &dyn Replay,
    ) -> Result<Option<NearbyHistory>> {
        let held = self.origin - self.lead_rows();
        let earliest = held.max(first.saturating_sub(ANCHOR_SPACING));
        let mut own = checkpoint.filter(|cp| cp.position() < first);
        loop {
            let take_own = own.is_some_and(|cp| {
                anchor.as_ref().is_none_or(|point| point.position() <= cp.position())
            });
            let candidate = if take_own { own.take().cloned() } else { anchor.take() };
            let Some(point) = candidate.filter(|cp| cp.position() + 1 >= earliest) else { break; };
            let at = point.position();
            if take_own || self.validate_checkpoint(meta, &point).is_ok() {
                if let Some(point) = self.retained_history_point(meta, point, replay)? {
                    return Ok(Some(NearbyHistory::Point(point)));
                }
            }
            if !take_own {
                anchor = at.checked_sub(1).and_then(|at| meta.anchors.nearest(at));
            }
        }
        Ok((meta.since >= earliest).then_some(NearbyHistory::Start))
    }

    fn retained_history_point(
        &self, meta: &ComputedMeta, checkpoint: CheckpointRef, replay: &dyn Replay,
    ) -> Result<Option<HistoryPoint>> {
        let raw_start = match replay.checkpoint_raw_start(&meta.directive, &checkpoint) {
            Ok(start) => start,
            Err(VolasError::Value(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        let held = self.origin - self.lead_rows();
        let end = checkpoint.position() + 1;
        if raw_start.is_some_and(|start| !(held.max(meta.since)..=end).contains(&start)) {
            return Ok(None);
        }
        Ok(Some(HistoryPoint {
            checkpoint,
            raw_rows: raw_start.map_or(0, |start| end - start),
        }))
    }
}
