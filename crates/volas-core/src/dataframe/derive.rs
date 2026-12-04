//! The one owner of what a frame derived from another keeps of it. Every derivation —
//! a row selection, a column projection, a relabelling, a cast, a time-zone change —
//! is one of these methods; the binding only maps its arguments onto them.
//!
//! - A **contiguous row selection** (the rows `[start, end)` in order, however it is
//!   written) continues the source's series: its row 0 keeps its absolute position
//!   ([`DataFrame::origin`]) and every cached directive column stays cached, with its
//!   values and with what continuing it needs — the carried states of the source's last
//!   valid row when the selection ends there (else none: a continuation computes them
//!   from what the selection keeps), the nearest checkpoint of a recursion's history
//!   before its first row (one the source keeps, one of its anchors, or the history's
//!   start — taken, not replayed, when it is within `ANCHOR_SPACING` rows; replayed
//!   through [`Replay`] otherwise), and the **lead**: the data rows before row 0 that
//!   recomputing its first rows reads, back to that checkpoint. Every recursion carries
//!   continuation state; the directive layer owns that state's representation.
//! - A **column projection** keeps the rows and the listed columns, each as data: a
//!   listed cached column's values, never continued. A **column removal** keeps
//!   every other column as it is, cached ones continuing.
//! - Every **other derivation** — rows not contiguous in order, a cast, a rename, a new
//!   index, a time-zone change — starts a **new series**: its row 0 at position 0 and its
//!   data columns only. A cached column is dropped; requested again, it is computed from
//!   the new frame's own rows.
//!
//! A selection of rows by positions decides between the two structurally, on the
//! positions alone ([`DataFrame::select_rows`]).

use crate::column::ColumnData;
use std::collections::HashMap;
use std::sync::Arc;

use crate::column::Column;
use crate::error::{Result, VolasError};
use crate::seeded_hash::SeededHashMap;
use crate::index::{Index, IndexKind};

use super::{admit_layout, Checkpoint, CheckpointRef, ComputedMeta, DataFrame, Reach, ANCHOR_SPACING, STALE_BY_APPEND};

/// Whether a derived frame continues the source series or starts a new one.
///
/// The single owner deciding computation coordinates (`origin`, `stale_by`) and
/// continuation metadata (`computed`, `lead`) across frame derivations:
///
/// - [`Derivation::Continue`] keeps the source series's absolute position
///   (`origin + start`) and stale cause (and, for row selections / column
///   removals, its cached directives and lead history).
/// - [`Derivation::NewSeries`] starts a new series at position `0` with a fresh
///   stale cause (`STALE_BY_APPEND`), no cached directives, and no lead history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Derivation {
    /// Continue the source series's computation coordinates (and continuation, where carried).
    Continue,
    /// Start a new series at position 0 with no cached directives or lead.
    NewSeries,
}

impl Derivation {
    #[inline]
    fn origin(self, source: &DataFrame, start: usize) -> usize {
        match self {
            Derivation::Continue => source.origin + start,
            Derivation::NewSeries => 0,
        }
    }

    #[inline]
    fn stale_by(self, source: &DataFrame) -> &'static str {
        match self {
            Derivation::Continue => source.stale_by,
            Derivation::NewSeries => STALE_BY_APPEND,
        }
    }
}

/// The continuation states as of a row and the row before it (`(after, before)`).
pub type CarriedStates = (Vec<f64>, Option<Vec<f64>>);

/// Staged checkpoint update applied atomically during [`DataFrame::compact_tail_with_checkpoints`].
#[doc(hidden)]
pub enum CompactionCheckpoint {
    /// Promote the pending checkpoint captured at `at` into retained history without re-boxing.
    PromotePending { at: usize },
    /// Record a freshly computed checkpoint (or the error that prevented forming one).
    Set(std::result::Result<Checkpoint, Option<VolasError>>),
}

/// The directive layer's half of a contiguous selection: the history of a recursive
/// cached column carried by its state at a row the source frame keeps no point of it
/// near. The core knows where a column's history is; only the directive layer can replay
/// it.
pub trait Replay {
    /// For the recursive cached column `name` of `frame` (carried by its state): the
    /// checkpoint of its history as of the row before `frame`'s row `start` — replayed
    /// from the history `frame` holds of the column (the nearest anchor, its checkpoint
    /// or the history's start), reading the rows in place. `Ok(None)` when it cannot be
    /// replayed; `Err(VolasError::Memory(_))` when replay exceeds host memory.
    fn boundary(&self, frame: &DataFrame, name: &str, start: usize) -> Result<Option<Checkpoint>>;

    /// The continuation states as of rows `end - 1` and `end - 2`, lazily recovered
    /// from this cached column's history. The directive layer owns their format.
    fn continuation(&self, frame: &DataFrame, name: &str, end: usize) -> Result<Option<CarriedStates>>;
}

/// A replay that never has the history (core tests: a selection that needs it keeps the
/// column without a checkpoint).
#[cfg(test)]
pub(crate) struct NoReplay;

#[cfg(test)]
impl Replay for NoReplay {
    fn continuation(&self, _: &DataFrame, _: &str, _: usize) -> Result<Option<CarriedStates>> {
        Ok(None)
    }

    fn boundary(&self, _: &DataFrame, _: &str, _: usize) -> Result<Option<Checkpoint>> {
        Ok(None)
    }
}

impl Reach {
    /// The rows before a row that recomputing it — or resuming the column into it —
    /// reads at most: what a frame must hold, in its own rows or its lead, before its
    /// first row for that row to be recomputed exactly. A resume reads one row past the
    /// lookback of its command (the row its window drops), so at least `lookback + 1`.
    pub fn lead(&self) -> usize {
        self.continuation.max(self.resume).max(self.lookback + 1)
    }


}

impl DataFrame {
    /// Build a frame that **shares this frame's schema** (names + lookup, both
    /// `Arc`-cloned) over freshly derived `columns` / `index`, with no cached column and
    /// no lead — the shape every derivation starts from. Row 0 of the result is at
    /// absolute position `origin`. Slice/take/reduce retain the source dtypes;
    /// coercion retires the schema identity at its checked conversion boundary.
    pub(super) fn same_schema(&self, columns: Vec<Column>, index: Index, origin: usize) -> DataFrame {
        let height = columns.first().map_or(index.len(), |c| c.len()); // no columns: the index
        DataFrame {
            names: Arc::clone(&self.names),
            name_to_idx: Arc::clone(&self.name_to_idx),
            columns,
            index: Arc::new(index),
            height,
            computed: SeededHashMap::default(),
            first_computed: None,
            origin,
            stale_by: STALE_BY_APPEND,
            lead: None,
            raw_checkpoints: 0,
        }
    }

    /// The data columns (every column but the cached directive ones), by name, in order.
    pub fn data_names(&self) -> Vec<String> {
        self.names.iter().filter(|n| !self.computed.contains_key(n.as_str())).cloned().collect()
    }

    /// A new series of these rows: the data columns of `self` as they are (taken with
    /// `columns`, one per name in `names`), over `index`, its row 0 at position 0.
    fn new_series(names: Vec<String>, columns: Vec<Column>, index: Index) -> Result<DataFrame> {
        DataFrame::new(names, columns, Some(index))
    }

    /// The data columns' names and values.
    fn data_parts(&self) -> (Vec<String>, Vec<Column>) {
        let names = self.data_names();
        let columns = names.iter().map(|n| self.columns[self.name_to_idx[n]].clone()).collect();
        (names, columns)
    }

    /// Cumulative byte footprint of materializing `[start, end)` across all columns
    /// and the index, accounting for live float `spare` capacity and in-place reuse.
    fn slice_footprint(&self, start: usize, end: usize, spare: usize, in_place: bool) -> u128 {
        let col_bytes = if in_place {
            crate::sum_column_bytes(&self.columns, |c| c.compact_range_bytes(start, end, spare))
        } else if spare > 0 {
            crate::sum_column_bytes(&self.columns, |c| c.slice_with_spare_bytes(start, end, spare))
        } else {
            crate::sum_column_bytes(&self.columns, |c| c.slice_bytes(start, end))
        };
        col_bytes.saturating_add(self.index.slice_bytes(start, end))
    }

    /// Admit the cumulative byte footprint of materializing rows `[start, end)`
    /// across all columns and the index before any slice allocates.
    pub fn admit_slice_bytes(&self, start: usize, end: usize) -> Result<()> {
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        crate::admit_bytes(end - start, self.slice_footprint(start, end, 0, false), "frame slice bytes")
    }

    /// Admit the column and index footprint of compacting to the last `rows` rows
    /// before staging boundary checkpoints.
    #[doc(hidden)]
    pub fn admit_compact_tail_bytes(&self, rows: usize) -> Result<()> {
        let end = self.height;
        let start = end.saturating_sub(rows);
        if start == 0 {
            return Ok(());
        }
        let kept = end - start;
        crate::admit_bytes(kept, self.slice_footprint(start, end, kept, true), "frame slice bytes")
    }

    // --- contiguous row selections ----------------------------------------------------

    /// The rows `[start, end)` as a continuation of this frame's series (see the module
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
        let col_index_bytes = self.slice_footprint(start, end, if live { kept } else { 0 }, false);
        crate::admit_bytes(kept, col_index_bytes, "frame slice bytes")?;
        let computed = self.continued_columns(start, end, replay, live)?;
        let lead_bytes = self.lead_before_bytes(start, &computed);
        if lead_bytes > 0 {
            crate::admit_bytes(kept, col_index_bytes.saturating_add(lead_bytes), "frame slice bytes")?;
        }
        let mut copied_lead = None;
        let columns: Vec<Column> = if live {
            self.columns.iter().map(|c| c.slice_with_spare(start, end, kept)).collect::<Result<Vec<_>>>()?
        } else if end > start
            && self.width() > 1 && self.columns.iter().all(|c| matches!(c, Column { data: ColumnData::F64(_) }))
        {
            // Row selections keep no source allocation alive. One bounded slab
            // avoids repeating large allocator mappings per column; a write
            // materializes only the affected column's range.
            let rows = end - start;
            let lead_rows = self.copied_slab_lead_rows(start, &computed);
            let raw = self.width() - computed.len();
            if lead_rows > 0 && self.first_computed == Some(raw) {
                let (columns, lead) = self.copy_float_prefix_rows(start, end, raw, lead_rows)?;
                copied_lead = Some(lead);
                columns
            } else {
                let total = rows
                    .checked_mul(self.width())
                    .and_then(|v| lead_rows.checked_mul(raw).and_then(|l| v.checked_add(l)))
                    .ok_or_else(|| crate::capacity::reservation_error(rows, "float slab values"))?;
                let mut values = crate::reserve_rows::<f64>(total, "float slab values")?;
                for col in &self.columns {
                    values.extend_from_slice(&col.as_f64().expect("checked floats")[start..end]);
                }
                let (owner, lead) = self.finish_copied_slab_lead(start, &computed, lead_rows, values);
                copied_lead = lead;
                self.columns.iter().enumerate().map(|(i, col)| {
                    let range = i * rows..(i + 1) * rows;
                    let buffer = crate::buffer::Buffer::from_shared_known_range(
                        Arc::clone(&owner), range, col.known_has_nan() == Some(false),
                        col.known_input_fact(),
                    ).expect("copied slab range");
                    Column { data: ColumnData::F64(buffer) }
                }).collect()
            }
        } else {
            self.columns.iter().map(|c| c.slice(start, end)).collect::<Result<Vec<_>>>()?
        };
        let mut df = self.same_schema(columns, self.index.try_slice(start, end)?, self.origin + start);
        df.stale_by = self.stale_by;
        df.replace_computed(computed);
        df.lead = match copied_lead {
            Some(lead) => Some(lead),
            None => self.lead_before(start, &df.computed)?,
        };
        // Same schema and same cached names: preserve the memo directly. The lead
        // was already built to exactly the wanted reach, so no second trim is needed.
        df.first_computed = self.first_computed;
        #[cfg(debug_assertions)]
        df.debug_check();
        Ok(df)
    }

    fn continued_columns(&self, start: usize, end: usize, replay: &dyn Replay, live: bool)
        -> Result<SeededHashMap<Arc<str>, ComputedMeta>>
    {
        self.continued_columns_with(start, end, replay, live, Vec::new())
    }

    fn continued_columns_with(
        &self,
        start: usize,
        end: usize,
        replay: &dyn Replay,
        live: bool,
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
            let mut continued = self.continued_with(name, meta, start, end, replay, update)?;
            // Compaction replaces its source immediately. Preserve the recycled
            // buffer, which becomes unique when that source is dropped, rather
            // than allocate it again at the first resumed row of every cycle.
            if live { continued.scratch = meta.scratch.clone(); }
            computed.insert(name.clone(), continued);
        }
        Ok(computed)
    }

    /// The last `rows` rows, as a bounded window keeps them when it drops its older ones:
    /// the contiguous selection ending at the last row (which never replays — every
    /// column's states describe its last valid row, which it keeps).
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
        if start == 0 { return Ok(()); }
        let kept = end - start;
        let col_index_bytes = self.slice_footprint(start, end, kept, true);
        crate::admit_bytes(kept, col_index_bytes, "frame slice bytes")?;
        let computed = self.continued_columns_with(start, end, replay, true, checkpoints)?;
        let lead_bytes = self.lead_before_bytes(start, &computed);
        if lead_bytes > 0 {
            crate::admit_bytes(kept, col_index_bytes.saturating_add(lead_bytes), "frame slice bytes")?;
        }
        let lead = self.lead_before(start, &computed)?;
        let index = self.index.try_slice(start, end)?;
        let mut replacements: Vec<(usize, Column)> = Vec::new();
        for (pos, column) in self.columns.iter().enumerate() {
            if let Some(replacement) = column.prepare_compact(start, end, kept)? {
                crate::reserve_row_storage(1, "compacted columns", |n| replacements.try_reserve(n))?;
                replacements.push((pos, replacement));
            }
        }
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
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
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
        let (override_cp, clear_pending, override_lost) = match update {
            None => (None, false, None),
            Some(CompactionCheckpoint::PromotePending { at }) => {
                match meta.pending.as_ref().filter(|p| p.position() == at) {
                    Some(promoted) => (Some(Some(promoted.clone())), true, Some(None)),
                    None => (None, false, None),
                }
            }
            Some(CompactionCheckpoint::Set(Ok(cp))) => (Some(Some(CheckpointRef::from(cp))), false, Some(None)),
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
        let own = meta.resume_ready(self.origin)
            && meta.state_at + 1 == last
            && valid > 0;
        // a checkpoint is replayed from over the rows after it: kept when the selection
        // holds them (its rows, whatever its output cursor says)
        let covers = |at: usize| (first..=held_end).contains(&(at + 1));
        let kept = effective_cp.filter(|cp| covers(cp.position())).cloned();
        // a recursion carried by its state whose history starts before the selection: what
        // every recompute of its rows replays from — the nearest point of its history
        // before the selection (a checkpoint of this frame's, one of its anchors, or the
        // history's start), kept with the rows after it in the lead, when it is within
        // `ANCHOR_SPACING` rows; else its checkpoint at the selection's boundary, replayed
        // now (forming the anchors it passes)
        let carried = meta.reach.history.recursive() && meta.since < first;
        let boundary_needed = carried && kept.is_none();
        let (mut anchors, nearest) = meta.anchors.selection(first, last.saturating_sub(1), boundary_needed.then(|| first - 1));
        let lazy = match carried && kept.is_none() {
            true => self.nearest_history(meta, effective_cp, first, nearest),
            false => None,
        };
        let boundary = match boundary_needed && lazy.is_none() {
            true => {
                let boundary = replay.boundary(self, name, start)?.map(CheckpointRef::from);
                // A distant replay may publish new anchors on the selected rows.
                anchors = meta.anchors.bounded(first, last.saturating_sub(1));
                boundary
            }
            false => None,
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
        Ok(ComputedMeta {
            directive: Arc::clone(&meta.directive),
            reach: meta.reach,
            valid_rows: valid,
            state,
            state_before_last: before,
            since: meta.since,
            state_at: last.saturating_sub(1),
            scratch: None,
            checkpoint: kept.or(lazy.flatten()).or(boundary),
            // the anchors of its history before its last row, where it agrees with this frame's
            anchors,
            pending: if clear_pending {
                None
            } else {
                meta.pending.as_ref().filter(|cp| covers(cp.position())).cloned()
            },
            lost: match override_lost {
                Some(lost) => lost,
                None => meta.lost.clone(),
            },
            first_present: meta.first_present_before(held_end),
        })
    }

    /// The nearest point of recursion `meta`'s history before absolute row `first` that a
    /// replay can start from over rows this frame holds (its own or its lead's), within
    /// `ANCHOR_SPACING` rows of `first`: `Some(Some(checkpoint))` — this frame's
    /// checkpoint or the nearest of its anchors, the later — or `Some(None)`, the
    /// history's start, when it has no checkpoint before `first`. `None` when the
    /// nearest is farther (or not held).
    fn nearest_history(
        &self,
        meta: &ComputedMeta,
        checkpoint: Option<&CheckpointRef>,
        first: usize,
        anchor: Option<CheckpointRef>,
    ) -> Option<Option<CheckpointRef>> {
        let held = self.origin - self.lead_rows(); // the first row this frame holds
        let near = |from: usize| from >= held && first - from <= ANCHOR_SPACING;
        let own = checkpoint.filter(|cp| cp.position() < first).cloned();
        let nearest = match (own, anchor) {
            (Some(a), Some(b)) => Some(if a.position() >= b.position() { a } else { b }),
            (a, b) => a.or(b),
        };
        match nearest {
            Some(cp) => near(cp.position() + 1).then_some(Some(cp)),
            None => near(meta.since).then_some(None),
        }
    }

    /// The rows `[start, end)` to READ (a reader's view of a frame's visible rows): their
    /// values, each cached column marked as one over its valid rows, and nothing that
    /// continues it — no state, checkpoint or lead. It is never appended to and never
    /// derived from: a derivation maps its rows onto this frame instead
    /// ([`rows`](Self::rows)).
    pub fn view_rows(&self, start: usize, end: usize) -> Result<DataFrame> {
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        self.admit_slice_bytes(start, end)?;
        let held_end = self.origin + end;
        let columns: Vec<Column> = self.columns.iter().map(|c| c.slice(start, end)).collect::<Result<Vec<_>>>()?;
        let mut df = self.same_schema(columns, self.index.try_slice(start, end)?, self.origin + start);
        df.stale_by = self.stale_by;
        df.computed.reserve(self.computed.len());
        for (name, meta) in &self.computed {
            let valid = meta.valid_rows.saturating_sub(start).min(end - start);
            let mut view = ComputedMeta { valid_rows: valid, ..meta.view(held_end) };
            view.state_at = (self.origin + start + valid).saturating_sub(1);
            df.computed.insert(name.clone(), view);
        }
        df.first_computed = self.first_computed;
        Ok(df)
    }

    /// Derive rows `[start, end)` keeping this frame's schema (all columns as plain
    /// data, no cached directives, no lead), with computation coordinates decided by
    /// `mode`: [`Derivation::Continue`] keeps `self.origin + start` (internal same-series
    /// view); [`Derivation::NewSeries`] resets row 0 to position `0` with a fresh stale
    /// cause. Full-height derivations share column and index storage without copying.
    pub fn derive_slice(&self, start: usize, end: usize, mode: Derivation) -> Result<DataFrame> {
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        let (columns, index) = if start == 0 && end == self.height {
            (self.columns.clone(), Arc::clone(&self.index))
        } else {
            self.admit_slice_bytes(start, end)?;
            let columns = self.columns.iter().map(|c| c.slice(start, end)).collect::<Result<Vec<_>>>()?;
            (columns, Arc::new(self.index.try_slice(start, end)?))
        };
        let df = DataFrame {
            names: Arc::clone(&self.names),
            name_to_idx: Arc::clone(&self.name_to_idx),
            columns,
            index,
            height: end - start,
            computed: SeededHashMap::default(),
            first_computed: None,
            origin: mode.origin(self, start),
            stale_by: mode.stale_by(self),
            lead: None,
            raw_checkpoints: 0,
        };
        #[cfg(debug_assertions)]
        df.debug_check();
        Ok(df)
    }

    /// A `[start, end)` row slice that does **not** carry the cached-directive metadata —
    /// for a READ-ONLY same-series derivation that is never appended to (a refresh probe,
    /// a row-select feeding a computation). Retains `origin + start` through
    /// [`Derivation::Continue`]; use [`derive_slice`](Self::derive_slice) with
    /// [`Derivation::NewSeries`] for a new series, or [`rows`](Self::rows) to continue
    /// cached directives.
    pub fn slice_data(&self, start: usize, end: usize) -> Result<DataFrame> {
        self.derive_slice(start, end, Derivation::Continue)
    }

    // --- selections of rows by position --------------------------------------------------

    /// The rows at `positions`, decided structurally on the positions alone: rows that are
    /// contiguous and in order are the contiguous selection ([`rows`](Self::rows)); any
    /// other selection — rows out of order, repeated or with gaps, or none — is a new
    /// series of the data columns ([`take_data`](Self::take_data)).
    pub fn select_rows(&self, positions: &[usize], replay: &dyn Replay) -> Result<DataFrame> {
        if positions.iter().any(|&i| i >= self.height) {
            return Err(VolasError::Shape("index selection position out of bounds".into()));
        }
        match positions {
            [first, ..] if positions.windows(2).all(|w| w[1] == w[0] + 1) => {
                self.rows(*first, first + positions.len(), replay)
            }
            _ => self.take_data(positions),
        }
    }

    /// The rows selected by a boolean `mask` ([`select_rows`](Self::select_rows)).
    pub fn filter_mask(&self, mask: &[bool], replay: &dyn Replay) -> Result<DataFrame> {
        if mask.len() != self.height {
            return Err(VolasError::Shape(format!(
                "boolean mask length {} != frame height {}",
                mask.len(),
                self.height
            )));
        }
        let positions: Vec<usize> = mask.iter().enumerate().filter_map(|(i, &b)| b.then_some(i)).collect();
        self.select_rows(&positions, replay)
    }

    /// The rows at `positions` as a new series: the data columns only, row 0 at position
    /// 0.
    pub fn take_data(&self, positions: &[usize]) -> Result<DataFrame> {
        let index = self.index.take(positions)?;
        let (names, columns) = self.data_parts();
        crate::admit_column_bytes(positions.len(), &columns, "gathered frame bytes", |c| {
            c.gather_bytes(positions.iter().copied())
        })?;
        let columns = columns.iter().map(|c| c.take(positions)).collect::<Result<Vec<_>>>()?;
        DataFrame::new_series(names, columns, index)
    }

    /// Gather a positional stride as a new series. A range index carries its
    /// labels without a gather buffer, even when there are no columns or rows.
    pub fn take_data_stride(&self, stride: crate::index::RowStride) -> Result<DataFrame> {
        stride.check(self.height)?;
        if let Some(index) = self.index.strided_range(stride)? {
            let (names, mut columns) = self.data_parts();
            crate::admit_column_bytes(stride.iter().len(), &columns, "gathered frame bytes", |c| {
                c.gather_bytes(stride.iter())
            })?;
            for col in &mut columns {
                *col = col.gather(stride.iter(), 0, 0)?;
            }
            DataFrame::new_series(names, columns, index)
        } else {
            self.take_data(&stride.positions()?)
        }
    }

    /// Every column's values at `positions` (cached ones as values), row 0 at position 0
    /// — a read of the rows (a row, a column's values), never a frame that continues: it
    /// carries no cached column.
    pub fn take(&self, positions: &[usize]) -> Result<DataFrame> {
        let index = self.index.take(positions)?;
        crate::admit_column_bytes(positions.len(), &self.columns, "gathered frame bytes", |c| {
            c.gather_bytes(positions.iter().copied())
        })?;
        let columns: Vec<Column> = self.columns.iter().map(|c| c.take(positions)).collect::<Result<Vec<_>>>()?;
        Ok(self.same_schema(columns, index, 0))
    }

    // --- column projections ----------------------------------------------------------------

    /// Derive columns `names` over rows `[start, end)` as plain data (no cached
    /// directives, no lead), with coordinates and stale cause decided by `mode`:
    /// - [`Derivation::Continue`]: internal same-series view (`origin = self.origin + start`).
    /// - [`Derivation::NewSeries`]: public new-series projection (`origin = 0`, fresh stale cause).
    pub fn derive_columns(
        &self,
        names: &[String],
        start: usize,
        end: usize,
        mode: Derivation,
    ) -> Result<DataFrame> {
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        let mut columns = Vec::with_capacity(names.len());
        let mut name_to_idx = SeededHashMap::with_capacity_and_hasher(names.len(), Default::default());
        for (i, n) in names.iter().enumerate() {
            columns.push(self.column(n)?.clone());
            if name_to_idx.insert(n.clone(), i).is_some() {
                return Err(VolasError::Value(format!("duplicate column name \"{n}\"")));
            }
        }
        let (columns, index) = if start == 0 && end == self.height {
            (columns, Arc::clone(&self.index))
        } else {
            let total = crate::sum_column_bytes(&columns, |c| c.slice_bytes(start, end))
                .saturating_add(self.index.slice_bytes(start, end));
            crate::admit_bytes(end - start, total, "frame slice bytes")?;
            let sliced = columns.iter().map(|c| c.slice(start, end)).collect::<Result<Vec<_>>>()?;
            (sliced, Arc::new(self.index.try_slice(start, end)?))
        };
        let df = DataFrame {
            names: Arc::new(names.to_vec()),
            columns,
            name_to_idx: Arc::new(name_to_idx),
            index,
            height: end - start,
            computed: SeededHashMap::default(),
            first_computed: None,
            origin: mode.origin(self, start),
            stale_by: mode.stale_by(self),
            lead: None,
            raw_checkpoints: 0,
        };
        #[cfg(debug_assertions)]
        df.debug_check();
        Ok(df)
    }

    /// Derive this frame's data columns (excluding cached directive columns) over rows
    /// `[start, end)` under `mode`. Shares schema storage directly when no column is
    /// cached.
    pub fn derive_data(&self, start: usize, end: usize, mode: Derivation) -> Result<DataFrame> {
        if self.computed.is_empty() {
            self.derive_slice(start, end, mode)
        } else {
            self.derive_columns(&self.data_names(), start, end, mode)
        }
    }

    /// Build a new series over this frame's column names and index holding freshly
    /// transformed or cast `columns` (`origin = 0`, fresh stale cause, no cached
    /// directives, no lead). Retires the shared `names` schema identity because column
    /// dtypes may differ from `self`.
    pub fn derive_new_series_columns(&self, columns: Vec<Column>) -> Result<DataFrame> {
        if columns.len() != self.names.len() {
            return Err(VolasError::Shape(format!(
                "{} names but {} columns",
                self.names.len(),
                columns.len()
            )));
        }
        for (n, c) in self.names.iter().zip(&columns) {
            if c.len() != self.height {
                return Err(VolasError::Shape(format!(
                    "column \"{n}\" has length {} but frame height is {}",
                    c.len(),
                    self.height
                )));
            }
            admit_layout(n, c)?;
        }
        let df = DataFrame {
            names: Arc::new((*self.names).clone()),
            name_to_idx: Arc::clone(&self.name_to_idx),
            columns,
            index: Arc::clone(&self.index),
            height: self.height,
            computed: SeededHashMap::default(),
            first_computed: None,
            origin: 0,
            stale_by: STALE_BY_APPEND,
            lead: None,
            raw_checkpoints: 0,
        };
        #[cfg(debug_assertions)]
        df.debug_check();
        Ok(df)
    }

    /// The columns `names`, in that order, over the same rows, each a data column: a
    /// listed cached column keeps its values as this frame shows them and is plain data
    /// from then on — never continued, even with its inputs alongside; an unlisted
    /// one is dropped. This internal same-series data view retains computation
    /// coordinates via [`Derivation::Continue`]; use [`project`](Self::project) for a
    /// public new-series projection.
    pub fn select(&self, names: &[String]) -> Result<DataFrame> {
        self.derive_columns(names, 0, self.height, Derivation::Continue)
    }

    /// A public column projection of rows `[start, end)`: the listed values are
    /// ordinary data in a new series, with their own computation coordinates
    /// ([`Derivation::NewSeries`]). Internal same-series data views use
    /// [`select`](Self::select) and keep their origin.
    pub fn project(&self, names: &[String], start: usize, end: usize) -> Result<DataFrame> {
        self.derive_columns(names, start, end, Derivation::NewSeries)
    }

    /// This frame without the columns `names` (a name that is not a column is ignored):
    /// every other column as it is, over the same rows — a cached one still cached and
    /// continuing, with its states, checkpoint and anchors — and the lead trimmed to what
    /// the cached columns left read (a column removal, not a projection: continues via
    /// [`Derivation::Continue`]).
    pub fn drop_columns(&self, names: &[String]) -> Result<DataFrame> {
        let mut dropped = vec![false; self.names.len()];
        for name in names {
            if let Some(pos) = self.column_pos(name) {
                dropped[pos] = true;
            }
        }
        let keep: Vec<String> = self
            .names
            .iter()
            .enumerate()
            .filter(|&(i, _)| !dropped[i])
            .map(|(_, n)| n.clone())
            .collect();
        let mut df = self.derive_columns(&keep, 0, self.height, Derivation::Continue)?;
        let computed = keep.iter().filter_map(|n| self.computed.get_key_value(n.as_str()).map(|(key, m)| (Arc::clone(key), m.forked(self.origin)))).collect();
        df.replace_computed(computed);
        df.refresh_first_computed();
        if !df.computed.is_empty() {
            df.lead = self.lead.as_ref().map(|l| l.over(&df));
            df.retrim_lead()?;
        }
        #[cfg(debug_assertions)]
        df.debug_check();
        Ok(df)
    }

    // --- new series ------------------------------------------------------------------------

    /// The rename `mapping` takes effect as: its entries whose source is a data column of
    /// this frame (pandas ignores a name that is not a column; a cached column is not
    /// carried by a rename). The one resolution every part of a renamed frame follows.
    pub fn renaming(&self, mapping: &HashMap<String, String>) -> HashMap<String, String> {
        mapping
            .iter()
            .filter(|(from, _)| self.has_column(from) && !self.is_computed(from))
            .map(|(from, to)| (from.clone(), to.clone()))
            .collect()
    }

    /// Rename columns (pandas `rename(columns=...)`) — a new series of the data columns,
    /// renamed as [`renaming`](Self::renaming) resolves `mapping`.
    pub fn rename(&self, mapping: &HashMap<String, String>) -> Result<DataFrame> {
        let mapping = self.renaming(mapping);
        let (names, columns) = self.data_parts();
        let names = names.into_iter().map(|n| mapping.get(&n).cloned().unwrap_or(n)).collect();
        DataFrame::new_series(names, columns, (*self.index).clone())
    }

    /// Cast the named data columns to new dtypes (pandas `astype`) — a new series of the
    /// data columns; a name that is not one is a [`VolasError::ColumnNotFound`].
    pub fn astype(&self, mapping: &HashMap<String, crate::dtype::DType>) -> Result<DataFrame> {
        let mut data_pos = vec![None; self.width()];
        let data_cap = self.width() - self.computed.len();
        let mut names = Vec::with_capacity(data_cap);
        let mut columns = Vec::with_capacity(data_cap);
        for (i, (n, c)) in self.names.iter().zip(&self.columns).enumerate() {
            if !self.is_computed_at(i) {
                data_pos[i] = Some(columns.len());
                names.push(n.clone());
                columns.push(c.clone());
            }
        }
        let mut cast_bytes = 0u128;
        let mut resolved = Vec::with_capacity(mapping.len());
        for (name, dtype) in mapping {
            let pos = self
                .column_pos(name)
                .and_then(|i| data_pos[i])
                .ok_or_else(|| VolasError::ColumnNotFound(name.clone()))?;
            if columns[pos].dtype() != *dtype {
                cast_bytes = cast_bytes.saturating_add(crate::dtype_storage_bytes(*dtype, self.height));
            }
            resolved.push((pos, *dtype));
        }
        crate::admit_bytes(self.height, cast_bytes, "cast frame bytes")?;
        for (pos, dtype) in resolved {
            columns[pos] = columns[pos].cast(dtype)?;
        }
        DataFrame::new_series(names, columns, (*self.index).clone())
    }

    /// Move data column `name` into the row index (pandas `set_index`) — a new series of
    /// the other data columns labelled by it ([`with_labels`](Self::with_labels)). The index
    /// records the column's name (pandas keeps it, so `reset_index` restores the column
    /// label).
    pub fn set_index(&self, name: &str) -> Result<DataFrame> {
        let labels = self.column(name)?.clone();
        let rest: Vec<String> = self.data_names().into_iter().filter(|n| n != name).collect();
        if rest.len() == self.data_names().len() {
            return Err(VolasError::ColumnNotFound(name.to_string())); // a cached column
        }
        self.derive_columns(&rest, 0, self.height, Derivation::NewSeries)?
            .with_labels(&labels, crate::tz::Tz::Naive, Some(name.to_string()))
    }

    /// The data columns re-labelled by `labels` (one per row; a datetime column's labels in
    /// zone `tz`, the index named `name`; pandas `DataFrame(df, index=...)`) — a new series.
    /// Every frame's labels are unique ([`Index::from_column_tz`]): a repeated label raises,
    /// consecutive or not (only the fine bars a cumulation is fed keep re-send semantics).
    pub fn with_labels(&self, labels: &Column, tz: crate::tz::Tz, name: Option<String>) -> Result<DataFrame> {
        if labels.len() != self.height {
            return Err(VolasError::Shape(format!("index length {} != frame height {}", labels.len(), self.height)));
        }
        let index = Index::from_column_tz(labels, tz)?.with_name(name);
        self.reindexed(index)
    }

    /// Move the row index into a leading column `label` (pandas `reset_index`) — or
    /// discard it (`None`) — under a fresh `RangeIndex`: a new series of the data columns.
    pub fn reset_index(&self, label: Option<&str>) -> Result<DataFrame> {
        let (mut names, mut columns) = self.data_parts();
        if let Some(label) = label {
            if self.has_column(label) && !self.is_computed(label) {
                return Err(VolasError::Value(format!(
                    "reset_index: column name {label:?} already exists (would duplicate)"
                )));
            }
            names.insert(0, label.to_string());
            columns.insert(0, self.index.to_column()?);
        }
        DataFrame::new_series(names, columns, Index::new(None, crate::IndexKind::Range { start: 0, len: self.height })?)
    }

    /// Change the DatetimeIndex's **display / matching** timezone without moving any
    /// instant (pandas `tz_convert`) — a new series of the data columns. Errors if the
    /// index is not a DatetimeIndex, or is naive (an unanchored wall clock has no zone to
    /// convert from: `tz_localize` it first, as pandas requires).
    pub fn tz_convert(&self, tz: crate::tz::Tz) -> Result<DataFrame> {
        match self.index.kind() {
            IndexKind::Datetime(_, cur) if cur.is_aware() => self.reindexed((*self.index).clone().with_tz(tz)),
            IndexKind::Datetime(..) => Err(VolasError::DType(
                "cannot tz_convert a tz-naive DatetimeIndex; use tz_localize to anchor it first".into(),
            )),
            _ => Err(VolasError::DType("tz_convert requires a DatetimeIndex".into())),
        }
    }

    /// Tag the DatetimeIndex's zone directly, without the naive-axis guard of
    /// [`Self::tz_convert`] — for importers (`from_pandas`) whose instants are ALREADY true
    /// UTC and arrive carrying their zone; not a user-facing API. A new series.
    pub fn set_index_tz(&self, tz: crate::tz::Tz) -> Result<DataFrame> {
        match self.index.kind() {
            IndexKind::Datetime(..) => self.reindexed((*self.index).clone().with_tz(tz)),
            _ => Err(VolasError::DType("set_index_tz requires a DatetimeIndex".into())),
        }
    }

    /// Reinterpret the index's **wall clock** as `tz` (pandas `tz_localize`): each instant
    /// is recomputed so the displayed wall clock is unchanged but now correct for `tz` — a
    /// new series of the data columns. Errors if the index is not a naive DatetimeIndex or
    /// a wall clock does not exist in `tz` (a DST gap).
    pub fn tz_localize(&self, tz: crate::tz::Tz) -> Result<DataFrame> {
        let (values, cur) = match self.index.kind() {
            IndexKind::Datetime(v, cur) => (v, cur),
            _ => return Err(VolasError::DType("tz_localize requires a DatetimeIndex".into())),
        };
        // Localize anchors an UNanchored wall clock; an already-aware axis must use
        // tz_convert (re-localizing would silently reinterpret instants).
        if cur.is_aware() {
            return Err(VolasError::DType(format!(
                "index is already tz-aware ({}); use tz_convert",
                cur.name()
            )));
        }
        // `Tz` owns the wall clock -> instant conversion (sub-second digits kept; a DST
        // gap / fold or an instant past the range raises); a NaT label stays NaT.
        let shifted = tz.localize_values(values, cur)?;
        self.reindexed(Index::new(None, crate::IndexKind::Datetime(shifted.into(), tz))?.with_name(self.index.name().map(String::from)))
    }

    /// The data columns over `index` (same length): a new series.
    fn reindexed(&self, index: Index) -> Result<DataFrame> {
        let (names, columns) = self.data_parts();
        DataFrame::new_series(names, columns, index)
    }
}
