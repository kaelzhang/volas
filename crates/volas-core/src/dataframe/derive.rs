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
//!   recomputing its first rows reads, including any raw rows the checkpoint borrows.
//!   The directive layer owns the representation of each recursion's continuation state.
//! - A **column projection** keeps the rows and the listed columns, each as data: a
//!   listed cached column's values, never continued. A **column removal** keeps
//!   every other column's values. Cached columns continue if all their inputs survive.
//! - Every **other derivation** — rows not contiguous in order, a cast, a rename, a new
//!   index, a time-zone change — starts a **new series**: its row 0 at position 0 and its
//!   data columns only. A cached column is dropped; requested again, it is computed from
//!   the new frame's own rows.
//!
//! A selection of rows by positions decides between the two structurally, on the
//! positions alone ([`DataFrame::select_rows`]).

use std::collections::HashMap;
use std::sync::Arc;

use crate::column::Column;
use crate::error::{Result, VolasError};
use crate::materialization::MemoryBudget;
use crate::seeded_hash::SeededHashMap;
use crate::index::{Index, IndexKind};

use super::{admit_layout, Checkpoint, ComputedMeta, DataFrame, Directive, Reach, STALE_BY_APPEND};
use super::generation::SourceDirectory;

fn gather_columns_lower_bytes(columns: &[Column], rows: usize) -> u128 {
    columns.iter().fold(0u128, |bytes, col| {
        let layout = crate::column::selection::storage(col.dtype(), rows, col.has_missing(), 0);
        bytes.saturating_add(layout.bytes())
    })
}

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
    /// The first absolute row a checkpoint still borrows from raw inputs, beyond
    /// the directive's fixed resume reach. Owned state and warm-up return `None`.
    /// An invalid state record returns `VolasError::Value`.
    fn checkpoint_raw_start(&self, _directive: &Directive, _point: &Checkpoint) -> Result<Option<usize>> {
        Ok(None)
    }

    /// For the recursive cached column `name` of `frame` (carried by its state): the
    /// checkpoint of its history as of the row before `frame`'s row `start` — replayed
    /// from the history `frame` holds of the column (the nearest anchor, its checkpoint
    /// or the history's start), reading the rows in place. Seal borrowed raw inputs
    /// that would be lost at that boundary. `Ok(None)` when it cannot be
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

/// An owned frame slice bound to the input and the planned allocations.
pub struct FrameSlicePlan<'a> {
    source: &'a DataFrame,
    storage: SliceStorage<'a>,
}

impl FrameSlicePlan<'_> {
    /// Copy the admitted slice as a new series with the given index metadata.
    pub fn execute(self, admitted: &mut crate::AdmittedPlan, name: Option<String>, tz: crate::Tz) -> Result<DataFrame> {
        let (columns, index) = self.storage.execute(admitted)?;
        self.source.same_schema(columns, index.with_name(name).with_tz(tz), 0)
    }
}

struct SliceStorage<'a> {
    columns: &'a [Column],
    index: &'a Index,
    start: usize,
    end: usize,
    column_slots: crate::PlanSlot,
    index_slot: crate::PlanSlot,
    vector_slot: crate::PlanSlot,
}

impl<'a> SliceStorage<'a> {
    fn new(columns: &'a [Column], index: &'a Index, start: usize, end: usize, mat: &mut crate::MaterializationPlan) -> Self {
        use crate::{BufferKind, Lifetime::Persistent, SharingMode::Owned};
        let index_slot = mat.push(index.slice_buffer_kind(start, end), Owned, Persistent);
        let vector_slot = mat.push(BufferKind::RawWords {
            count: columns.len(), elem_bytes: std::mem::size_of::<Column>(),
        }, Owned, Persistent);
        let column_slots = mat.next_slot();
        for col in columns {
            mat.push(col.slice_buffer_kind(start, end, 0), Owned, Persistent);
        }
        Self { columns, index, start, end, column_slots, index_slot, vector_slot }
    }

    fn execute(self, admitted: &mut crate::AdmittedPlan) -> Result<(Vec<Column>, Index)> {
        let mut columns = admitted.alloc_vec(self.vector_slot, self.columns.len())?;
        for (i, col) in self.columns.iter().enumerate() {
            columns.push(col.slice_admitted(self.start, self.end, admitted, self.column_slots.offset(i))?);
        }
        let index = self.index.try_slice_admitted(self.start, self.end, admitted, self.index_slot)?;
        Ok((columns, index))
    }
}

impl DataFrame {
    /// Build a frame that **shares this frame's schema** (names + lookup, both
    /// `Arc`-cloned) over freshly derived `columns` / `index`, with no cached column and
    /// no lead — the shape every derivation starts from. Row 0 of the result is at
    /// absolute position `origin`. Slice/take/reduce retain the source dtypes;
    /// coercion retires the schema identity at its checked conversion boundary.
    pub(super) fn same_schema(&self, columns: Vec<Column>, index: impl Into<Arc<Index>>, origin: usize) -> Result<DataFrame> {
        let index = index.into();
        let height = columns.first().map_or(index.len(), Column::len);
        let end = crate::index::admit_origin(origin, height, false)?;
        let source = SourceDirectory::new(origin..end)?;
        Ok(self.same_schema_from_source(columns, index, origin, source))
    }

    pub(super) fn same_schema_from_source(
        &self, columns: Vec<Column>, index: impl Into<Arc<Index>>, origin: usize, source: SourceDirectory,
    ) -> DataFrame {
        let index = index.into();
        let height = columns.first().map_or(index.len(), Column::len);
        DataFrame {
            names: Arc::clone(&self.names),
            name_to_idx: Arc::clone(&self.name_to_idx),
            columns,
            index,
            height,
            computed: SeededHashMap::default(),
            first_computed: None,
            origin,
            stale_by: STALE_BY_APPEND,
            lead: None,
            raw_checkpoints: 0,
            source,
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
    pub(super) fn slice_footprint(&self, start: usize, end: usize, spare: usize, in_place: bool) -> u128 {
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

    // --- contiguous row selections (see `compact.rs`) ------------------------------------

    /// The rows `[start, end)` to READ (a reader's view of a frame's visible rows): their
    /// values, each cached column marked as one over its valid rows, and nothing that
    /// continues it — no state, checkpoint or lead. It is never appended to and never
    /// derived from: a derivation maps its rows onto this frame instead
    /// ([`rows`](Self::rows)).
    pub fn view_rows(&self, start: usize, end: usize) -> Result<DataFrame> {
        self.view_rows_with_budget(start, end, &mut MemoryBudget::host_default())
    }

    pub(super) fn view_rows_with_budget(&self, start: usize, end: usize, budget: &mut MemoryBudget) -> Result<DataFrame> {
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        let origin = self.origin + start;
        let held_end = self.origin + end;
        let mut scope = budget.scope();
        let source = self.source.select(origin..held_end, std::iter::empty(), &mut scope)?;
        let (columns, index) = self.slice_columns_in_budget(&self.columns, start, end, &mut scope)?;
        let mut df = self.same_schema_from_source(columns, index, origin, source);
        df.stale_by = self.stale_by;
        df.computed.reserve(self.computed.len());
        for (name, meta) in &self.computed {
            let valid = meta.valid_rows.saturating_sub(start).min(end - start);
            let view = ComputedMeta { valid_rows: valid, ..meta.view(held_end) };
            df.computed.insert(name.clone(), view);
        }
        df.first_computed = self.first_computed;
        scope.commit();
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
            let (columns, index) = self.slice_columns_and_index(&self.columns, start, end)?;
            (columns, Arc::new(index))
        };
        let mut df = match mode {
            Derivation::Continue => {
                let origin = self.origin + start;
                let source = self.source.select(origin..self.origin + end, std::iter::empty(), &mut MemoryBudget::host_default())?;
                self.same_schema_from_source(columns, index, origin, source)
            }
            Derivation::NewSeries => self.same_schema(columns, index, 0)?,
        };
        df.stale_by = mode.stale_by(self);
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

    /// Materialize scratch rows for a directive and report the retained column,
    /// index buffer, and source directory bytes while they are live.
    #[doc(hidden)]
    pub fn slice_data_for_execution(
        &self, start: usize, end: usize, workspace: Option<crate::materialization::AdmittedWorkspace>, resident: u128,
    ) -> Result<(DataFrame, u128)> {
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        let mut budget = match workspace {
            Some(workspace) => workspace.memory_budget(end - start, resident)?,
            None => {
                let mut budget = MemoryBudget::host_default();
                budget.charge_persistent(end - start, resident, "frame slice bytes")?;
                budget
            }
        };
        let baseline = budget.committed();
        let origin = self.origin + start;
        let source = self.source.select(origin..self.origin + end, std::iter::empty(), &mut budget)?;
        let (columns, index) = self.slice_columns_in_budget(&self.columns, start, end, &mut budget)?;
        let mut frame = self.same_schema_from_source(columns, index, origin, source);
        frame.stale_by = self.stale_by;
        Ok((frame, budget.committed() - baseline))
    }

    fn slice_columns_and_index(&self, columns: &[Column], start: usize, end: usize) -> Result<(Vec<Column>, Index)> {
        self.slice_columns_in_budget(columns, start, end, &mut MemoryBudget::host_default())
    }

    fn slice_columns_in_budget(
        &self, columns: &[Column], start: usize, end: usize,
        budget: &mut MemoryBudget,
    ) -> Result<(Vec<Column>, Index)> {
        let mut mat = crate::MaterializationPlan::new("frame slice bytes", end - start);
        let plan = SliceStorage::new(columns, &self.index, start, end, &mut mat);
        let mut admitted = mat.admit(budget)?;
        let (columns, index) = plan.execute(&mut admitted)?;
        admitted.finish();
        Ok((columns, index))
    }

    /// Plan an owned new-series slice inside a larger materialization.
    pub fn plan_owned_slice<'a>(
        &'a self, start: usize, end: usize, mat: &mut crate::MaterializationPlan,
    ) -> FrameSlicePlan<'a> {
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        FrameSlicePlan { source: self, storage: SliceStorage::new(&self.columns, &self.index, start, end, mat) }
    }

    // --- selections of rows by position --------------------------------------------------

    /// The rows at `positions`, decided structurally on the positions alone: rows that are
    /// contiguous and in order (including an empty selection at row zero) continue
    /// via [`rows`](Self::rows). Rows out of order, repeated or with gaps start a new
    /// series of the data columns via [`take_data`](Self::take_data).
    pub fn select_rows(&self, positions: &[usize], replay: &dyn Replay) -> Result<DataFrame> {
        if positions.iter().any(|&i| i >= self.height) {
            return Err(VolasError::Shape("index selection position out of bounds".into()));
        }
        match crate::index::RowSelection::Positions(positions).contiguous_range() {
            Some((first, end)) => self.rows(first, end, replay),
            None => self.take_data(positions),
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
    /// 0. Index and column allocations are admitted together in one [`crate::MaterializationPlan`].
    pub fn take_data(&self, positions: &[usize]) -> Result<DataFrame> {
        self.index.validate_take(positions)?;
        let (names, columns) = self.data_parts();
        let (columns, index) = self.gather_columns_and_index(&columns, positions)?;
        DataFrame::new_series(names, columns, index)
    }

    /// Gather a positional stride as a new series. A range index carries its
    /// labels without a gather buffer, even when there are no columns or rows.
    pub fn take_data_stride(&self, stride: crate::index::RowStride) -> Result<DataFrame> {
        stride.check(self.height)?;
        if let Some(index) = self.index.strided_range(stride)? {
            let (names, columns) = self.data_parts();
            let count = stride.iter().len();
            let role = "gathered frame bytes";
            let mut budget = MemoryBudget::host_default();
            budget.check_transient(count, gather_columns_lower_bytes(&columns, count), role)?;
            let mut mat = crate::MaterializationPlan::new(role, count);
            let mut cache: [Option<(crate::ColumnIdentity, crate::BufferKind)>; 4] = [None; 4];
            let mut next_cache = 0usize;
            let first_slot = mat.next_slot();
            for col in &columns {
                let id = col.storage_identity();
                let kind = if let Some((_, cached)) = cache.iter().flatten().find(|&&(k, _)| k == id) {
                    *cached
                } else {
                    let computed = col.gather_buffer_kind(stride.iter(), 0, 0)?;
                    cache[next_cache] = Some((id, computed));
                    next_cache = (next_cache + 1) & 3;
                    computed
                };
                mat.push(kind, crate::SharingMode::Owned, crate::Lifetime::Persistent);
            }
            let mut admitted = mat.admit(&mut budget)?;
            let out = columns
                .iter()
                .enumerate()
                .map(|(i, col)| col.gather_admitted(stride.iter(), 0, 0, &mut admitted, first_slot.offset(i)))
                .collect::<Result<Vec<_>>>()?;
            admitted.finish();
            DataFrame::new_series(names, out, index)
        } else {
            self.take_data(&stride.positions()?)
        }
    }

    /// Every column's values at `positions` (cached ones as values), row 0 at position 0
    /// — a read of the rows (a row, a column's values), never a frame that continues: it
    /// carries no cached column.
    pub fn take(&self, positions: &[usize]) -> Result<DataFrame> {
        self.index.validate_take(positions)?;
        let (columns, index) = self.gather_columns_and_index(&self.columns, positions)?;
        self.same_schema(columns, index, 0)
    }

    fn gather_columns_and_index(
        &self,
        columns: &[Column],
        positions: &[usize],
    ) -> Result<(Vec<Column>, Index)> {
        let role = "gathered frame bytes";
        let count = positions.len();
        let mut budget = MemoryBudget::host_default();
        let labels = self.index.take_layout_for_count(count).buffer_kind().bytes();
        budget.check_transient(count, labels.saturating_add(gather_columns_lower_bytes(columns, count)), role)?;
        let index_kind = self.index.take_layout(positions.iter().copied()).buffer_kind();
        let mut mat = crate::MaterializationPlan::new(role, count);
        let index_slot = mat.push(index_kind, crate::SharingMode::Owned, crate::Lifetime::Persistent);
        let mut cache: [Option<(crate::ColumnIdentity, crate::BufferKind)>; 4] = [None; 4];
        let mut next_cache = 0usize;
        let first_slot = mat.next_slot();
        for col in columns {
            let id = col.storage_identity();
            let kind = if let Some((_, cached)) = cache.iter().flatten().find(|&&(k, _)| k == id) {
                *cached
            } else {
                let computed = col.gather_buffer_kind(positions.iter().copied(), 0, 0)?;
                cache[next_cache] = Some((id, computed));
                next_cache = (next_cache + 1) & 3;
                computed
            };
            mat.push(kind, crate::SharingMode::Owned, crate::Lifetime::Persistent);
        }
        let mut admitted = mat.admit(&mut budget)?;
        let index = self.index.take_admitted(positions, &mut admitted, index_slot)?;
        let out = columns
            .iter()
            .enumerate()
            .map(|(i, col)| col.gather_admitted(positions.iter().copied(), 0, 0, &mut admitted, first_slot.offset(i)))
            .collect::<Result<Vec<_>>>()?;
        admitted.finish();
        Ok((out, index))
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
            let (columns, index) = self.slice_columns_and_index(&columns, start, end)?;
            (columns, Arc::new(index))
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
            source: match mode {
                Derivation::Continue => self.source.select(self.origin + start..self.origin + end, std::iter::empty(), &mut crate::MemoryBudget::host_default())?,
                Derivation::NewSeries => SourceDirectory::new(0..end - start)?,
            },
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
            source: SourceDirectory::new(0..self.height)?,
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

    /// Remove the named columns, ignoring absent names, and continue the source series.
    /// The directive owner tests `inputs_present` against the retained column values.
    /// A cached column missing an input becomes plain data. The retained caches keep
    /// their states, checkpoints and anchors, and the lead is trimmed to what they read.
    pub fn drop_columns(
        &self, names: &[String], inputs_present: impl Fn(&Directive, &DataFrame) -> bool,
    ) -> Result<DataFrame> {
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
        let computed = keep.iter().filter_map(|n| {
            self.computed.get_key_value(n.as_str())
                .filter(|(_, meta)| inputs_present(&meta.directive, &df))
        })
            .map(|(key, meta)| Ok((Arc::clone(key), meta.forked(self.origin)?)))
            .collect::<Result<_>>()?;
        df.replace_computed(computed);
        df.refresh_first_computed();
        if !df.computed.is_empty() {
            df.lead = self.lead.as_ref().map(|l| l.over(&df));
            df.retrim_lead()?;
        }
        df.source = self.source_for_selection(&df.computed, df.origin, df.height, df.lead_rows(), &mut crate::MemoryBudget::host_default())?;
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
        let base = self.derive_data(0, self.height(), Derivation::NewSeries)?;
        let mut targets = Vec::with_capacity(mapping.len());
        for (name, dtype) in mapping {
            let pos = base.column_pos(name).ok_or_else(|| VolasError::ColumnNotFound(name.clone()))?;
            targets.push((pos, crate::CastTarget::DType(*dtype)));
        }
        base.cast_columns(&targets, 0)
    }

    /// Cast the columns at `targets`' positions (pandas `astype`, `DataFrame(...,
    /// dtype=...)`) — a new series over this frame's columns, every cast column
    /// admitted at once beside `live_bytes` the caller already holds, before the
    /// first one is produced. The one frame-level cast admission.
    pub fn cast_columns(&self, targets: &[(usize, crate::CastTarget<'_>)], live_bytes: u128) -> Result<DataFrame> {
        // every column's dtype is checked before any column is admitted or cast
        let mut retained = live_bytes;
        let mut scratch = 0;
        for &(pos, target) in targets {
            let layout = crate::column::plan::cast_lower_bound(&self.columns()[pos], target)?;
            retained = retained.saturating_add(layout.persistent_bytes());
            scratch = scratch.max(layout.transient_bytes());
        }
        let role = "cast frame bytes";
        let mut budget = crate::MemoryBudget::host_default();
        budget.check_transient(self.height(), retained.saturating_add(scratch), role)?;
        let plan = crate::ColumnOpPlan::for_astype(self.columns(), targets, live_bytes, role);
        let mut admitted = plan.admit(&mut budget)?;
        if targets.is_empty() {
            admitted.finish();
            return self.derive_data(0, self.height(), Derivation::NewSeries);
        }
        let mut columns = self.columns().to_vec();
        for (idx, &(pos, target)) in targets.iter().enumerate() {
            let out = columns[pos].cast_to(target)?;
            admitted.record_output(idx, &columns[pos], &out);
            columns[pos] = out;
        }
        admitted.finish();
        self.derive_new_series_columns(columns)
    }

    /// Apply one column operation to every column after admitting `op`'s planned
    /// output for the whole frame at once against the host, so a frame whose
    /// outputs together exceed physical memory is refused before any column is
    /// produced; each produced column is audited against its planned slot. The
    /// outer result is the admission; the inner one is `apply`'s.
    pub fn map_columns<E>(
        &self,
        op: crate::ColumnOp,
        role: &'static str,
        mut apply: impl FnMut(usize, &Column) -> std::result::Result<Column, E>,
    ) -> Result<std::result::Result<Vec<Column>, E>> {
        let mut budget = crate::MemoryBudget::host_default();
        let mut retained = 0u128;
        let mut scratch = 0u128;
        for col in self.columns() {
            let lower = crate::column::plan::scan_lower_bound(col, op)
                .unwrap_or_else(|| crate::column::plan_column_op(col, op));
            retained = retained.saturating_add(lower.persistent_bytes());
            scratch = scratch.max(lower.transient_bytes());
        }
        budget.check_transient(self.height(), retained.saturating_add(scratch), role)?;
        let plan = crate::ColumnOpPlan::for_columns(self.columns(), op, role);
        let mut admitted = plan.admit(&mut budget)?;
        let mut columns = Vec::with_capacity(self.width());
        for (pos, col) in self.columns().iter().enumerate() {
            match apply(pos, col) {
                Ok(out) => {
                    admitted.record_output(pos, col, &out);
                    columns.push(out);
                }
                Err(error) => return Ok(Err(error)),
            }
        }
        admitted.finish();
        Ok(Ok(columns))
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
