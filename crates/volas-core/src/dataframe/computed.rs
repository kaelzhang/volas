//! The materialized-directive (computed) column cache lifecycle on a
//! [`DataFrame`]: recording a cached directive result, tracking staleness
//! after an append, incrementally refreshing its tail, and invalidating it on
//! a manual write. The cache (`DataFrame::computed`) is private frame state;
//! these methods own its invariants:
//! - rows `[0, valid_rows)` hold valid values, and only a contiguous extension of
//!   them (a write starting at or before `valid_rows`, ending inside the frame) moves
//!   the cursor;
//! - a carried state is resumed only from the row its proof describes, which is
//!   the last valid row;
//! - warm-up is counted on the column's processed history (`since` to the last valid
//!   row, absolute positions), never on a slice's local row numbers.

use std::sync::Arc;

use crate::column::Column;
use crate::error::{Result, VolasError};
use crate::{DType, IndicatorOptions};

use super::{Anchors, Checkpoint, CheckpointBinding, ComputedMeta, DataFrame, Directive, Reach, StateBuffer, STALE_BY_APPEND, STALE_BY_WRITE};

#[cfg(test)]
thread_local! { pub(super) static WRITE_CURSOR_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

/// A stale cached column as the refresh reads it: its name, bound directive, reach,
/// valid-row cursor, and whether its processed history is past the warm-up
/// ([`ComputedMeta::warm`]).
/// `Name` defaults to `String`; shared snapshots use `Arc<str>` without copying names.
#[derive(Clone, Debug)]
pub struct StaleComputed<Name = String> {
    /// The column (= its canonical directive), owned or shared by the snapshot.
    pub name: Name,
    /// The bound directive it computes.
    pub directive: Directive,
    /// The rows the column reads around its own.
    pub reach: Reach,
    /// Rows `[0, valid_rows)` hold valid values.
    pub valid_rows: usize,
    /// The absolute position of the row the column's history starts at
    /// ([`ComputedMeta::since`]): before this frame's row 0 when the frame dropped it.
    pub since: usize,
    /// More than `lookback` rows of the column's history are processed.
    pub warm: bool,
    /// Whether the carried state describes this snapshot's last valid row.
    /// The step checks the live cursor again before using its words.
    #[doc(hidden)]
    pub state_ready: bool,
    /// The absolute position of the column's first present output, once one was
    /// published ([`DataFrame::computed_first_present`]).
    pub first_present: Option<usize>,
}

impl ComputedMeta {
    pub(super) fn resume_ready(&self, origin: usize) -> bool {
        self.state.is_some() && self.last_valid(origin).is_some_and(|at| self.proof_at(at + 1, false).is_some())
    }

    #[inline]
    pub(super) fn has_raw_checkpoint(&self) -> bool {
        self.checkpoint.as_ref().is_some_and(|cp| cp.has_raw_rows())
    }

    #[cold]
    #[inline(never)]
    pub(super) fn restart_history(&mut self, origin: usize) {
        self.since = origin;
        // An output before the frame's rows still ended the series' warm-up.
        self.first_present = self.first_present.filter(|&at| at < origin);
        self.state = None;
        self.state_before_last = None;
        self.state_bindings = None;
        self.checkpoint = None;
        self.pending = None;
        self.anchors = Anchors::default();
        self.lost = None;
    }
}

fn stale_snapshot<Name>(name: Name, meta: &ComputedMeta, origin: usize) -> StaleComputed<Name> {
    StaleComputed {
        name,
        directive: Arc::clone(&meta.directive),
        reach: meta.reach,
        valid_rows: meta.valid_rows,
        since: meta.since,
        warm: meta.warm(origin),
        state_ready: meta.resume_ready(origin),
        first_present: meta.first_present,
    }
}

impl DataFrame {
    /// Adjust `raw_checkpoints` in O(1) when one cached column's checkpoint changes
    /// between holding raw warm-up rows (`was_raw`) and not (`is_raw`).
    #[inline]
    pub(super) fn adjust_raw_checkpoints(&mut self, was_raw: bool, is_raw: bool) {
        if was_raw != is_raw {
            if is_raw {
                self.raw_checkpoints += 1;
            } else {
                self.raw_checkpoints -= 1;
            }
        }
    }

    /// Install a freshly built `computed` map and count its raw warm-up checkpoints
    /// in one linear pass.
    pub(super) fn replace_computed(
        &mut self,
        computed: crate::seeded_hash::SeededHashMap<Arc<str>, ComputedMeta>,
    ) {
        self.raw_checkpoints = computed.values().filter(|meta| meta.has_raw_checkpoint()).count();
        self.computed = computed;
    }

    /// Re-derive `first_computed` after the set of cached columns changed.
    pub(super) fn refresh_first_computed(&mut self) {
        self.first_computed = self.computed.keys().filter_map(|k| self.name_to_idx.get(k.as_ref()).copied()).min();
    }

    /// Maintain derived cache metadata after removing one entry from `computed`.
    pub(super) fn on_computed_removed(&mut self, removed: ComputedMeta) {
        self.adjust_raw_checkpoints(removed.has_raw_checkpoint(), false);
        self.refresh_first_computed();
    }

    /// Record that column `name` is a materialized result of `directive` (valid for all
    /// current rows), its history starting at this frame's row 0, reading `reach` rows
    /// around its own. An absent column name leaves the frame unchanged. Positions
    /// outside the float64-exact range are rejected before marking a column.
    /// A data column's raw lead is released. If a raw checkpoint, pending
    /// checkpoint or anchor reads the column, the call returns `VolasError::Value`.
    pub fn set_computed(&mut self, name: &str, directive: Directive, reach: Reach) -> Result<()> {
        let Some(pos) = self.column_pos(name) else { return Ok(()) };
        self.check_computed_positions()?;
        self.replace_column_role(pos, name, None, Some((directive, reach, Arc::from(name), Default::default())), 0)
    }

    /// Prepare history before publishing a whole-column write or marking existing
    /// values as computed. Replacing a cache starts its history at the current origin.
    pub(super) fn replace_column_role(
        &mut self, pos: usize, name: &str, values: Option<Column>, computed: Option<(Directive, Reach, Arc<str>, IndicatorOptions)>,
        protected_rows: usize,
    ) -> Result<()> {
        let was_computed = self.is_computed(name);
        let promoting = !was_computed && computed.is_some();
        let anchors = if promoting {
            self.prepare_raw_history_for_promotion(name, values.is_none())?
        } else {
            if let Some(col) = &values {
                // A data write must still join the historical rows the frame keeps.
                self.check_lead_dtype(name, col)?;
                self.check_checkpoint_dtype(name, col)?;
            }
            Vec::new()
        };
        let next_lead = if was_computed {
            self.prepared_trimmed_lead(|k| k == name)?
        } else {
            None
        };
        let identity = computed.as_ref().map(|(_, _, key, options)| (key, *options));
        let from = self.column_replacement_start(pos, name, values.as_ref(), identity, protected_rows);
        let changed = from.map(|at| {
            Ok::<_, VolasError>((self.source.rewrite(at, self.origin + self.height, &mut crate::MemoryBudget::host_default())?, self.prepare_cached_suffix(at)?))
        }).transpose()?;
        if promoting {
            Arc::make_mut(&mut self.names); // cached fold layouts may no longer write this column
            self.discard_raw_lead_column(name);
            for (cached, anchors) in anchors {
                self.computed.get_mut(cached.as_ref()).expect("prepared cache").anchors = anchors;
            }
        }
        if let Some(lead) = next_lead {
            self.lead = lead;
        }
        if let Some(col) = values {
            if self.columns[pos].dtype() != col.dtype() {
                Arc::make_mut(&mut self.names);
            }
            self.columns[pos] = col;
            if computed.is_none() {
                self.remove_computed_role(pos);
            }
        }
        if let (Some(at), Some((source, anchors))) = (from, changed) {
            self.source = source;
            self.install_kept_anchors(anchors);
            if !self.computed.is_empty() || computed.is_none() {
                self.invalidate_cached_suffix(at, STALE_BY_WRITE);
            }
        }
        if let Some(identity) = computed {
            self.record_computed(name, identity);
        }
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
    }

    pub(super) fn column_replacement_start(
        &self, pos: usize, name: &str, values: Option<&Column>,
        identity: Option<(&Arc<str>, IndicatorOptions)>, protected_rows: usize,
    ) -> Option<usize> {
        let old = self.computed.get(name);
        let column = &self.columns[pos];
        match (old, identity, values) {
            (Some(meta), Some((key, options)), _) if meta.binding_key == *key && meta.options == options
                && values.is_none_or(|col| column.dtype() == col.dtype()) => None,
            (Some(_), _, _) => Some(self.origin),
            (None, Some(_), _) => Some(self.origin),
            // A checked conversion keeps the protected rows' generation. Older
            // raw records keep their original schema until replay.
            (_, _, Some(col)) if column.dtype() != col.dtype()
                && (protected_rows != 0 || lossless_widening(column.dtype(), col.dtype())) =>
                Some(self.origin + protected_rows),
            (_, _, Some(col)) if column.dtype() != col.dtype() => Some(self.changed_column_start(name)),
            (_, _, Some(col)) => (protected_rows..self.height).find(|&row| !same_cell(column, row, col, row))
                .map(|row| self.origin + row),
            (_, _, None) => None,
        }
    }

    #[cold]
    #[inline(never)]
    fn prepare_raw_history_for_promotion(&self, name: &str, keep_anchors: bool) -> Result<Vec<(Arc<str>, Anchors)>> {
        // A raw checkpoint needs all of its operands when replayed. Dropping just
        // one operand would leave a structurally valid but unusable checkpoint.
        let mut frozen = Vec::new();
        for (cached, meta) in &self.computed {
            let refuse = || {
                VolasError::Value(format!(
                    "cannot mark column \"{name}\" as computed: a raw checkpoint of \"{cached}\" reads it"
                ))
            };
            if meta.checkpoint.iter().chain(&meta.pending).any(|point| point.reads_raw_column(name)) {
                return Err(refuse());
            }
            let anchors = meta.anchors.frozen_without_raw_column(name)?.ok_or_else(refuse)?;
            if keep_anchors {
                frozen.push((Arc::clone(cached), anchors));
            }
        }
        Ok(frozen)
    }

    /// Install metadata after the column and its retained raw history are prepared.
    pub(super) fn record_computed(
        &mut self, name: &str, (directive, reach, binding_key, options): (Directive, Reach, Arc<str>, IndicatorOptions),
    ) {
        if let Some(old) = self.computed.insert(
            Arc::from(name),
            ComputedMeta {
                directive,
                reach,
                options,
                binding_key,
                state_bindings: None,
                valid_rows: self.height,
                state: None,
                state_before_last: None,
                since: self.origin,
                checkpoint: None,
                checkpoint_raw_rows: 0,
                pending: None,
                anchors: Anchors::default(),
                lost: None,
                first_present: None,
            },
        ) {
            self.adjust_raw_checkpoints(old.has_raw_checkpoint(), false);
        }
        let (origin, height) = (self.origin, self.height);
        if let (Some(pos), Some(meta)) = (self.name_to_idx.get(name), self.computed.get_mut(name)) {
            meta.note_written(&self.columns[*pos], origin, 0, height);
        }
        self.refresh_first_computed();
    }

    pub fn computed_options(&self, name: &str) -> Option<IndicatorOptions> {
        Some(self.computed.get(name)?.options)
    }

    /// Schema key currently installed for this cached directive.
    pub fn computed_binding_key(&self, name: &str) -> Option<&str> {
        Some(&self.computed.get(name)?.binding_key)
    }

    pub fn computed_state_binding(&self, name: &str, previous: bool) -> Option<&CheckpointBinding> {
        let meta = self.computed.get(name)?;
        if previous && meta.state_before_last.is_none() { return None; }
        let end = (self.origin + meta.valid_rows).checked_sub(usize::from(previous))?;
        let binding = meta.proof_at(end, end == self.origin + self.height)?;
        (meta.matches_binding(binding) && self.proves_checkpoint(binding)).then_some(binding)
    }

    pub(super) fn endpoint_bindings<T>(
        &self, key: &Arc<str>, options: IndicatorOptions, since: usize,
        end: usize, states: &[Option<T>; 2],
    ) -> Result<[Option<CheckpointBinding>; 2]> {
        let binding = |index: usize| {
            states[index].as_ref().map(|_| {
                let covered = end.checked_sub(index)
                    .ok_or_else(|| VolasError::Value("invalid computed state endpoint".into()))?;
                self.checkpoint_binding(key.clone(), options, since, covered)
            }).transpose()
        };
        Ok([binding(0)?, binding(1)?])
    }

    pub(super) fn validate_checkpoint(&self, meta: &ComputedMeta, point: &Checkpoint) -> Result<()> {
        if !point.valid_record() || !meta.matches_binding(point.binding()) || !self.proves_checkpoint(point.binding()) {
            return Err(VolasError::Value("checkpoint does not match the computed column or its source".into()));
        }
        Ok(())
    }

    /// Capacity of the old endpoints that coexist with a recompute.
    #[doc(hidden)]
    pub fn computed_state_bytes(&self, name: &str) -> u128 {
        self.computed.get(name).map_or(0, |meta| meta.state_bytes())
    }

    /// Whether this frame carries any cached directive column.
    #[inline]
    pub fn has_computed(&self) -> bool {
        !self.computed.is_empty()
    }

    /// Whether the recorded stale cause is a column write rather than an append.
    #[doc(hidden)]
    #[inline]
    pub fn is_stale_by_write(&self) -> bool {
        self.stale_by == STALE_BY_WRITE
    }

    /// Whether any materialized directive column is stale (its `valid_rows` lags
    /// `height` after an `append`), i.e. a bulk read would see NaN until `fulfill`.
    pub fn has_stale_computed(&self) -> bool {
        self.computed.values().any(|m| m.valid_rows < self.height)
    }

    /// What left a cached column stale — "an append" or "a column write" — or `None`
    /// while every cached column is fresh.
    pub fn stale_cause(&self) -> Option<&'static str> {
        self.has_stale_computed().then_some(self.stale_by)
    }

    /// Borrow a cached column's already frozen resume state and the frame's origin — the
    /// `(&[f64], usize)` the resume kernels read — **without cloning** the state
    /// `Vec`. Lets the live refresh / rollover-finalize loops continue the recursion
    /// straight off the stored state instead of snapshotting a per-column copy.
    /// `None` if `name` is untracked or carries no state of its last valid row.
    pub fn computed_resume_state(&self, name: &str) -> Option<(&[f64], usize)> {
        Some((self.computed_resume_buffer(name)?.words()?, self.origin))
    }

    /// Copy the current words for a checkpoint while its source is still resident.
    #[doc(hidden)]
    pub fn copy_computed_checkpoint_words(&self, name: &str) -> Result<Option<Vec<f64>>> {
        self.computed_resume_buffer(name).map(|state| {
            let resident = self.computed_resume_resident(name) + super::StateWords::OWNED_HEADER_BYTES;
            state.copy_snapshot(resident, &mut crate::MemoryBudget::host_default()).map(super::StateSnapshot::into_owned)
        }).transpose()
    }

    /// Access the current continuation without freezing any live activity.
    #[doc(hidden)]
    pub fn computed_resume_buffer(&self, name: &str) -> Option<&StateBuffer> {
        let meta = self.computed.get(name)?;
        if !meta.resume_ready(self.origin) || self.computed_state_binding(name, false).is_none() {
            return None;
        }
        meta.state.as_ref()
    }

    /// Bytes of the undo state held beside the resume state during a
    /// block refresh. A projection of the resume state's own session is free.
    #[doc(hidden)]
    pub fn computed_resume_resident(&self, name: &str) -> u128 {
        self.computed.get(name).map_or(0, |meta| {
            meta.state_bytes() - StateBuffer::resident_bytes([meta.state.as_ref()])
        })
    }

    /// The absolute position of the row cached column `name`'s history starts at
    /// ([`ComputedMeta::since`]), if it is one.
    pub fn computed_since(&self, name: &str) -> Option<usize> {
        Some(self.computed.get(name)?.since)
    }

    /// The bound directive the cached column computes.
    pub fn computed_directive(&self, name: &str) -> Option<&Directive> {
        self.computed.get(name).map(|meta| &meta.directive)
    }

    /// The absolute position of cached column `name`'s first present value — where its
    /// warm-up ended — if one has been computed.
    pub fn computed_first_present(&self, name: &str) -> Option<usize> {
        self.computed.get(name)?.first_present
    }

    /// Whether the cached column has warmed up by `row` and still has recoverable history.
    pub fn computed_warmed_at(&self, name: &str, row: usize) -> bool {
        self.computed.get(name).is_some_and(|meta| {
            if meta.first_present.is_none_or(|first| first > row) || meta.lost.is_some() {
                return false;
            }
            if !meta.reach.history.recursive() {
                return true;
            }
            let lead = self.lead_rows();
            let held = self.origin - lead;
            let next = self.origin + meta.valid_rows;
            meta.since >= held
                || meta.checkpoint.as_ref().is_some_and(|point| {
                    point.position() + 1 >= held && point.position() < row.max(next)
                })
                || (meta.resume_ready(self.origin) && meta.valid_rows + lead >= meta.reach.resume)
        })
    }

    /// Snapshot of the materialized-directive columns (`name`, meta).
    pub fn computed_columns(&self) -> Vec<(String, ComputedMeta)> {
        self.computed
            .iter()
            .map(|(k, v)| (k.as_ref().to_owned(), v.clone()))
            .collect()
    }

    /// The stale materialized-directive columns ([`StaleComputed`]: the small cursor
    /// fields only, **never the carried `state` Vec**) — all of them, or just `only`.
    /// The live fulfill loop drives off this owned list (so it can take `&mut self` to
    /// write the refreshed tail) and borrows each column's state (and origin) on demand
    /// via [`computed_resume_state`](Self::computed_resume_state) just before resuming
    /// it, so no per-column `Vec<f64>` is deep-copied per fulfill.
    pub fn stale_computed_columns(&self, only: Option<&str>) -> Vec<StaleComputed> {
        self.stale_metadata(only)
            .map(|(name, meta)| stale_snapshot(name.as_ref().to_owned(), meta, self.origin))
            .collect()
    }

    /// An owned stale-column snapshot with shared names. A single column needs no
    /// allocation: the first item is inline and only further items use a Vec. Like
    /// `stale_computed_columns`, it holds no frame borrow or carried state, so the
    /// frame may be refreshed while consuming it.
    pub fn shared_stale_computed_columns(&self, only: Option<&str>) -> impl Iterator<Item = StaleComputed<Arc<str>>> + use<> {
        let mut items = self.stale_metadata(only)
            .map(|(name, meta)| stale_snapshot(Arc::clone(name), meta, self.origin));
        let first = items.next();
        let rest: Vec<_> = items.collect();
        first.into_iter().chain(rest)
    }

    fn stale_metadata<'a>(&'a self, only: Option<&'a str>) -> impl Iterator<Item = (&'a Arc<str>, &'a ComputedMeta)> {
        self.computed.iter().filter(move |(name, meta)| {
            meta.valid_rows < self.height && only.is_none_or(|target| target == name.as_ref())
        })
    }

    /// Stale cached columns with no first output yet, in no particular order. A column
    /// whose history before the frame is lost never computes again and is left out.
    /// Checks without allocating while every cached column has one or is fresh.
    #[doc(hidden)]
    pub fn cold_stale_computed_names(&self) -> Vec<Arc<str>> {
        let cold = |meta: &ComputedMeta| {
            meta.first_present.is_none() && meta.valid_rows < self.height && meta.lost.is_none()
        };
        if !self.computed.values().any(cold) {
            return Vec::new();
        }
        self.computed.iter().filter(|(_, meta)| cold(meta)).map(|(name, _)| Arc::clone(name)).collect()
    }

    /// Names of the cached columns whose values need refreshing.
    #[doc(hidden)]
    pub fn stale_computed_names(&self) -> impl Iterator<Item = &str> {
        self.stale_metadata(None).map(|(name, _)| name.as_ref())
    }

    /// The last row changed in place (a time-frame forming bar folded or replaced, or a
    /// row appended with the last row's label): mark each cached column stale from
    /// `last_row` on but **keep** what it carries. A column that was valid through that
    /// row drops back by one: its state as of the row before (`state_before_last`)
    /// becomes its state, so the refresh recomputes just that row from it (O(1) for a
    /// recursive kernel). The prior state retains the live buffer for the next step.
    /// The row transaction installs the prepared source generation before this step.
    pub(super) fn invalidate_computed_forming_row(&mut self, last_row: usize) {
        debug_assert_eq!(last_row + 1, self.height);
        self.invalidate_cached_suffix(self.origin + last_row, STALE_BY_APPEND);
    }

    /// A same-label append still asks to publish the forming row. When the
    /// input bits were identical, its source generation and checkpoints survive.
    pub(super) fn revisit_computed_forming_row(&mut self) {
        if !self.is_stale_by_write() || !self.has_stale_computed() {
            self.stale_by = STALE_BY_APPEND;
        }
        let row = self.height - 1;
        for meta in self.computed.values_mut() {
            meta.rewind_endpoint(self.origin + row, row);
        }
    }

    pub(super) fn remove_computed_role(&mut self, col: usize) {
        if let Some(old) = self.computed.remove(self.names[col].as_str()) {
            Arc::make_mut(&mut self.names);
            self.on_computed_removed(old);
        }
    }

    /// Invalidate after a whole-column write performed by a caller.
    pub fn invalidate_computed_on_write(&mut self, written_name: &str) -> Result<()> {
        let Some(pos) = self.column_pos(written_name) else { return Ok(()); };
        let at = self.changed_column_start(written_name);
        let source = self.source.rewrite(at, self.origin + self.height, &mut crate::MemoryBudget::host_default())?;
        let anchors = self.prepare_cached_suffix(at)?;
        let next_lead = self.prepared_trimmed_lead(|k| k == written_name)?;
        self.remove_computed_role(pos);
        if let Some(lead) = next_lead {
            self.lead = lead;
        }
        self.source = source;
        self.install_kept_anchors(anchors);
        self.invalidate_cached_suffix(at, STALE_BY_WRITE);
        Ok(())
    }

    pub(super) fn prepare_cached_suffix(&self, at: usize) -> Result<Vec<(Arc<str>, Anchors)>> {
        let mut prepared = Vec::new();
        for (name, meta) in &self.computed {
            if let Some(anchors) = meta.anchors.prepare_truncate(at)? {
                crate::reserve_row_storage(1, "retained anchors", |count| prepared.try_reserve(count))?;
                prepared.push((name.clone(), anchors));
            }
        }
        Ok(prepared)
    }

    pub(super) fn install_kept_anchors(&mut self, anchors: Vec<(Arc<str>, Anchors)>) {
        for (name, anchors) in anchors {
            if let Some(meta) = self.computed.get_mut(name.as_ref()) {
                meta.anchors = anchors;
            }
        }
    }

    pub(super) fn invalidate_cached_suffix(&mut self, at: usize, cause: &'static str) {
        self.stale_by = cause;
        let row = at.saturating_sub(self.origin);
        let mut removed_raw = 0;
        for meta in self.computed.values_mut() {
            if meta.checkpoint.as_ref().is_some_and(|point| point.position() >= at) {
                removed_raw += usize::from(meta.has_raw_checkpoint());
                meta.checkpoint = None;
            }
            if meta.pending.as_ref().is_some_and(|point| point.position() >= at) {
                meta.pending = None;
            }
            meta.rewind_endpoint(at, row);
        }
        self.raw_checkpoints -= removed_raw;
    }
}

impl ComputedMeta {
    fn rewind_endpoint(&mut self, at: usize, row: usize) {
        self.first_present = self.first_present.filter(|&first| first < at);
        if self.valid_rows <= row { return; }
        self.valid_rows = row;
        let before = row > 0 && self.proof_at(at, false).is_some();
        self.state = self.state_before_last.take().filter(|_| before);
        if self.state.is_none() {
            self.state_bindings = None;
        }
    }

    pub(super) fn matches_binding(&self, binding: &CheckpointBinding) -> bool {
        binding.same_history(&self.binding_key, self.options, self.since)
    }
}

fn lossless_widening(old: DType, new: DType) -> bool {
    old != new && Column::history_join_dtype(old, new).is_ok_and(|dtype| dtype == new)
}

pub(super) fn same_protected_prefix(old: &Column, new: &Column, rows: usize) -> bool {
    if old.dtype() != DType::F64 || new.dtype() != DType::F32 {
        return same_lossless_prefix(old, new, rows);
    }
    (0..rows).all(|row| match (old.is_valid(row), new.is_valid(row)) {
        (false, false) => true,
        (true, true) => {
            let was = old.get_f64(row);
            let now = new.get_f64(row);
            was.to_bits() == now.to_bits() || (was.is_nan() && now.is_nan())
        }
        _ => false,
    })
}

/// Check an unchanged prefix whose representation may have widened. Hidden NA payloads
/// are irrelevant, while present floating values retain their bits at the wider width.
pub(super) fn same_lossless_prefix(old: &Column, new: &Column, rows: usize) -> bool {
    if old.dtype() == new.dtype() {
        return (0..rows).all(|row| same_cell(old, row, new, row));
    }
    let float = new.dtype() == DType::F64;
    if !lossless_widening(old.dtype(), new.dtype()) || float && old.inexact_i64_for_float(0, rows).is_some() {
        return false;
    }
    (0..rows).all(|row| {
        let present = old.is_valid(row);
        present == new.is_valid(row) && (!present || if float {
            old.get_f64(row).to_bits() == new.get_f64(row).to_bits()
        } else {
            old.membership_key(row) == new.membership_key(row)
        })
    })
}

pub(super) fn same_cell(left: &Column, row: usize, right: &Column, other: usize) -> bool {
    use crate::column::ColumnData;
    if !left.is_valid(row) || !right.is_valid(other) {
        return left.is_valid(row) == right.is_valid(other);
    }
    match (&left.data, &right.data) {
        (ColumnData::F64(a, _), ColumnData::F64(b, _)) => a[row].to_bits() == b[other].to_bits(),
        (ColumnData::F32(a, _), ColumnData::F32(b, _)) => a[row].to_bits() == b[other].to_bits(),
        _ => left.cell_key(row) == right.cell_key(other),
    }
}
