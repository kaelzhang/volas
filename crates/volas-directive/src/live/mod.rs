//! Live directive execution aggregate root ([`LiveFrame`]), checkpoint history,
//! bounded window retention, and directive namespace ownership.

use std::borrow::Cow;
use std::sync::Arc;

use volas_compute::IndicatorOptions;
use volas_core::materialization::{AdmittedHashMap, AllocSink, BudgetScope};
use volas_core::{
    DataFrame, MemoryBudget, PhysicalRow, Result, ServingLeases, VolasError,
};

use crate::types::Ast;

mod compact;
pub(crate) mod computed;
pub mod coords;
mod diagnostics;
mod generation;
mod history;
mod lead;
mod mutate;
pub mod namespace;
pub(crate) mod publish;
mod selection;
mod service;
mod snapshot;
pub(crate) mod state_buffer;
mod transaction;
mod window;

pub use self::coords::{AbsRange, AbsRow, VisRow, VisibleView};
pub(crate) use self::generation::SourceView;
pub(crate) use self::history::{
    AnchorView, Anchors, Checkpoint, CheckpointBinding, CheckpointPhase, CheckpointRef, History,
    Reach, ANCHOR_SPACING,
};
pub(crate) use self::lead::lead_frame_in;
pub use self::diagnostics::{
    BoundRejection, BoundRejectionKind, BoundedError, ContinuationError, DeclarableConflict,
    DeclarableConflictKind, DirectiveError, LiveConflict, ServiceError,
};
pub use self::selection::{FrameEdit, RowSelection};
pub use self::snapshot::{ContinuationBytes, ContinuationIndexKind};
pub use self::transaction::RefreshOutcome;
pub use self::window::{BoundedLookback, BoundedOptions};
pub(crate) use self::window::WindowState;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StaleCause {
    Append,
    Write,
}

impl StaleCause {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Append => "an append",
            Self::Write => "a column write",
        }
    }
}

/// Retained failure recorded on a cached recursive directive whose history was lost.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum LostError {
    Core(VolasError),
    Directive(String),
}

impl LostError {
    pub(crate) fn to_service_error(&self) -> ServiceError {
        match self {
            Self::Core(err) => ServiceError::Core(err.clone()),
            Self::Directive(msg) => ServiceError::Directive(DirectiveError::Directive(msg.clone())),
        }
    }
}

/// Metadata for a materialized (cached) directive column.
#[derive(Debug)]
pub(crate) struct ComputedMeta {
    pub(crate) directive: Arc<Ast>,
    pub(crate) reach: Reach,
    pub(crate) options: IndicatorOptions,
    pub(crate) binding_key: Arc<str>,
    pub(crate) valid_rows: usize,
    pub(crate) state: Option<Arc<state_buffer::CarriedState>>,
    pub(crate) state_binding: Option<CheckpointBinding>,
    pub(crate) state_before_last: Option<Arc<state_buffer::CarriedState>>,
    pub(crate) state_before_last_binding: Option<CheckpointBinding>,
    pub(crate) spare_state: Option<Arc<state_buffer::CarriedState>>,
    pub(crate) spare_binding: Option<CheckpointBinding>,
    pub(crate) since: usize,
    pub(crate) checkpoint: Option<CheckpointRef>,
    pub(crate) pending: Option<CheckpointRef>,
    pub(crate) anchors: Anchors,
    pub(crate) lost: Option<LostError>,
    pub(crate) first_present: Option<std::num::NonZeroUsize>,
}

/// Concrete live frame combining a pure tabular [`DataFrame`] with cached directive
/// metadata, source generations, lead history, optional forming period, and optional
/// bounded window retention.
/// Per-ledger serving leases so refreshing or compacting on one ledger
/// replaces only that ledger's leases (preventing unbounded `LeaseNode`
/// growth and pinned compacted generations) while preserving leases held for
/// other ledgers (`V-02`).
#[derive(Clone, Default)]
pub(super) struct LedgerLeases {
    /// Kept sorted and unique by `ledger_id` so `set` and `merge_from` stay
    /// linear even when multiple live ledgers share one frame.
    entries: Vec<(usize, ServingLeases)>,
}

impl LedgerLeases {
    pub(super) fn from_one(ledger_id: usize, leases: ServingLeases) -> Self {
        let mut out = Self::default();
        out.set(ledger_id, leases);
        out
    }

    pub(super) fn set(&mut self, ledger_id: usize, leases: ServingLeases) {
        self.entries
            .retain(|(_, existing)| existing.is_ledger_live());
        let keep = !leases.is_empty() && leases.is_ledger_live();
        match self.entries.binary_search_by_key(&ledger_id, |(id, _)| *id) {
            Ok(pos) => {
                if keep {
                    self.entries[pos].1 = leases;
                } else {
                    self.entries.remove(pos);
                }
            }
            Err(pos) if keep => {
                self.entries.insert(pos, (ledger_id, leases));
            }
            Err(_) => {}
        }
    }

    pub(super) fn merge_from(&mut self, other: &Self, skip_ledger: Option<usize>) {
        self.entries
            .retain(|(_, existing)| existing.is_ledger_live());
        if self.entries.is_empty() {
            for (id, leases) in &other.entries {
                if skip_ledger == Some(*id) || !leases.is_ledger_live() {
                    continue;
                }
                self.entries.push((*id, leases.clone()));
            }
            return;
        }
        let mut merged = Vec::with_capacity(self.entries.len() + other.entries.len());
        let mut lhs = std::mem::take(&mut self.entries).into_iter().peekable();
        let mut rhs = other
            .entries
            .iter()
            .filter(|(id, leases)| skip_ledger != Some(*id) && leases.is_ledger_live())
            .peekable();
        loop {
            match (lhs.peek(), rhs.peek()) {
                (Some((l_id, _)), Some((r_id, _))) => match l_id.cmp(r_id) {
                    std::cmp::Ordering::Less => merged.push(lhs.next().expect("peeked")),
                    std::cmp::Ordering::Equal => {
                        merged.push(lhs.next().expect("peeked"));
                        let _ = rhs.next();
                    }
                    std::cmp::Ordering::Greater => {
                        let (id, leases) = rhs.next().expect("peeked");
                        merged.push((*id, leases.clone()));
                    }
                },
                (Some(_), None) => {
                    merged.extend(lhs);
                    break;
                }
                (None, Some(_)) => {
                    merged.extend(rhs.map(|(id, leases)| (*id, leases.clone())));
                    break;
                }
                (None, None) => break,
            }
        }
        self.entries = merged;
    }
}

/// Per-column serving leases so replacing or refreshing a column replaces only
/// that column's lease while preserving other columns' foreign leases (`V-02`).
#[derive(Clone, Default)]
pub(super) struct ColumnLeases {
    entries: Vec<(Arc<str>, ServingLeases)>,
}

impl ColumnLeases {
    pub(super) fn set(&mut self, name: &str, leases: ServingLeases) {
        self.entries
            .retain(|(_, existing)| existing.is_ledger_live());
        let keep = !leases.is_empty() && leases.is_ledger_live();
        if let Some(pos) = self.entries.iter().position(|(n, _)| n.as_ref() == name) {
            if !keep {
                self.entries.swap_remove(pos);
            } else {
                self.entries[pos].1 = leases;
            }
        } else if keep {
            self.entries.push((Arc::from(name), leases));
        }
    }

    pub(super) fn merge_from(&mut self, other: &Self) {
        self.entries
            .retain(|(_, existing)| existing.is_ledger_live());
        if self.entries.is_empty() {
            for (name, leases) in &other.entries {
                if leases.is_ledger_live() {
                    self.entries.push((Arc::clone(name), leases.clone()));
                }
            }
            return;
        }
        let existing_len = self.entries.len();
        for (name, leases) in &other.entries {
            if !leases.is_ledger_live() {
                continue;
            }
            if !self.entries[..existing_len]
                .iter()
                .any(|(existing, _)| existing.as_ref() == name.as_ref())
            {
                self.entries.push((Arc::clone(name), leases.clone()));
            }
        }
    }
}

/// Cold, lazily boxed map of cached directive metadata so plain [`LiveFrame`]s
/// stay compact enough for CPython's 512-byte small-object allocator.
#[derive(Default)]
pub(super) struct ComputedMap(Option<Box<AdmittedHashMap<Arc<str>, ComputedMeta>>>);

impl ComputedMap {
    pub(super) fn from_map(map: AdmittedHashMap<Arc<str>, ComputedMeta>) -> Self {
        if map.is_empty() {
            Self(None)
        } else {
            Self(Some(Box::new(map)))
        }
    }

    pub(super) fn with_capacity_in(capacity: usize, sink: &mut AllocSink<'_, '_>) -> Result<Self> {
        if capacity == 0 {
            Ok(Self(None))
        } else {
            Ok(Self(Some(Box::new(sink.hash_map(capacity)?))))
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.0.as_ref().is_none_or(|map| map.is_empty())
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |map| map.len())
    }

    #[inline]
    pub(super) fn contains_key(&self, key: &str) -> bool {
        self.0.as_ref().is_some_and(|map| map.contains_key(key))
    }

    #[inline]
    pub(super) fn get(&self, key: &str) -> Option<&ComputedMeta> {
        self.0.as_ref().and_then(|map| map.get(key))
    }

    #[inline]
    pub(super) fn get_mut(&mut self, key: &str) -> Option<&mut ComputedMeta> {
        self.0.as_mut().and_then(|map| map.get_mut(key))
    }

    #[inline]
    pub(super) fn remove(&mut self, key: &str) -> Option<ComputedMeta> {
        self.0.as_mut().and_then(|map| map.remove(key))
    }

    #[inline]
    pub(super) fn iter(&self) -> impl Iterator<Item = (&Arc<str>, &ComputedMeta)> {
        self.0.iter().flat_map(|map| map.iter())
    }

    pub(super) fn try_insert(
        &mut self,
        key: Arc<str>,
        value: ComputedMeta,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Option<ComputedMeta>> {
        let map = match &mut self.0 {
            Some(map) => map,
            None => self.0.insert(Box::new(sink.hash_map(1)?)),
        };
        map.try_insert(key, value, sink)
    }
}

pub struct LiveFrame {
    pub(super) frame: DataFrame,
    pub(super) forming: Option<Box<volas_time::FormingBar>>,
    pub(super) computed: ComputedMap,
    pub(super) first_computed: Option<usize>,
    pub(super) origin: usize,
    pub(super) stale_by: StaleCause,
    lead: Option<lead::Lead>,
    source: generation::SourceDirectory,
    pub(super) window: Option<Box<WindowState>>,
    pub(super) serving_leases: LedgerLeases,
    pub(super) column_leases: ColumnLeases,
}

// Keep `LiveFrame` well below CPython's 512-byte small-object allocator ceiling
// once wrapped in `PyDataFrame` (which adds a `u64` revision + PyO3/CPython header).
const _: () = assert!(std::mem::size_of::<LiveFrame>() <= 416);

/// Bind a directive against a [`LiveFrame`] by data identity (data columns only,
/// excluding cached directive columns).
pub fn bind_live_frame(frame: &LiveFrame, node: &Ast) -> std::result::Result<Ast, DirectiveError> {
    frame.source_view().bind_ast(node)
}

pub(crate) fn bind_for_live<'a>(
    frame: &LiveFrame,
    node: &'a Ast,
) -> std::result::Result<Cow<'a, Ast>, DirectiveError> {
    frame.source_view().bind(node)
}

impl LiveFrame {
    /// Wrap a pure tabular [`DataFrame`] in a fresh [`LiveFrame`].
    pub fn new(frame: DataFrame) -> std::result::Result<Self, ServiceError> {
        Self::new_in_budget(frame, &mut MemoryBudget::tracked())
    }

    pub fn new_in_budget(
        frame: DataFrame,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        let ledger_id = budget.ledger().ledger_id();
        let mut scope = budget.scope();
        frame.admit_storage_in(&mut scope)?;
        let mut live = Self::new_untracked_in(frame, &mut scope)?;
        live.serving_leases.set(ledger_id, scope.commit_leased()?);
        Ok(live)
    }

    fn new_untracked_in(frame: DataFrame, scope: &mut BudgetScope<'_>) -> Result<Self> {
        let source = {
            let mut sink = scope.sink("source directory");
            generation::SourceDirectory::new_in(0..frame.height(), &mut sink)?
        };
        let live = Self {
            frame,
            forming: None,
            computed: ComputedMap::default(),
            first_computed: None,
            origin: 0,
            stale_by: StaleCause::Append,
            lead: None,
            source,
            window: None,
            serving_leases: LedgerLeases::default(),
            column_leases: ColumnLeases::default(),
        };
        namespace::validate_schema(&live)?;
        Ok(live)
    }

    #[cfg(test)]
    pub(crate) fn with_window(frame: DataFrame, window: WindowState) -> Result<Self> {
        let mut budget = MemoryBudget::tracked();
        let mut scope = budget.scope();
        let mut live = Self::new_untracked_in(frame, &mut scope)?;
        live.window = Some(Box::new(window));
        scope.commit();
        Ok(live)
    }

    /// Underlying physical tabular frame.
    #[inline]
    pub fn frame(&self) -> &DataFrame {
        &self.frame
    }

    /// Borrowed read-only view of data columns and source generations.
    #[inline]
    pub(crate) fn source_view(&self) -> SourceView<'_> {
        SourceView::new(self)
    }

    /// Number of physical rows held by the underlying frame.
    #[inline]
    pub fn height(&self) -> usize {
        self.frame.height()
    }

    /// Number of columns held by the underlying frame.
    #[inline]
    pub fn width(&self) -> usize {
        self.frame.width()
    }

    /// Absolute coordinate of physical row 0.
    #[inline]
    pub fn origin(&self) -> usize {
        self.origin
    }

    /// Whether the column at physical position `pos` is a cached directive column.
    #[inline]
    pub fn is_computed_at(&self, pos: usize) -> bool {
        self.frame
            .names()
            .get(pos)
            .is_some_and(|name| self.computed.contains_key(name.as_str()))
    }

    /// Read-only view of this frame's visible row window.
    #[inline]
    pub fn visible_view(&self) -> VisibleView<'_> {
        let height = self.frame.height();
        let (phys_start, visible_len) = match &self.window {
            Some(w) => w.visible_phys_span(height),
            None => (PhysicalRow(0), height),
        };
        VisibleView::new(
            &self.frame,
            phys_start,
            visible_len,
            AbsRow(self.origin + phys_start.as_usize()),
        )
    }

    /// Whether a bounded window has accumulated enough rows to fill its logical capacity.
    #[inline]
    pub fn is_warmed(&self) -> bool {
        let Some(w) = &self.window else {
            return true;
        };
        let first_visible = self.visible_view().origin().as_usize();
        w.declared()
            .iter()
            .all(|name| self.computed_warmed_at(name, first_visible))
    }

    /// Human-readable cause if any cached computed column is currently stale.
    #[inline]
    pub fn stale_cause(&self) -> Option<&'static str> {
        self.stale_computed_names()
            .next()
            .map(|_| self.stale_by.as_str())
    }

    /// Bounded window configuration, if this frame is bounded.
    #[inline]
    pub(crate) fn window(&self) -> Option<&WindowState> {
        self.window.as_deref()
    }

    pub fn is_windowed(&self) -> bool {
        self.window.is_some()
    }

    pub(crate) fn computed_directive(&self, name: &str) -> Option<&Ast> {
        self.computed.get(name).map(|m| m.directive.as_ref())
    }

    pub(crate) fn set_window(&mut self, mut window: WindowState) {
        if window.declared().is_empty() && !self.computed.is_empty() {
            let cached: Vec<String> = self
                .frame
                .names()
                .iter()
                .filter(|n| self.is_computed(n))
                .cloned()
                .collect();
            window.set_declared(cached);
        }
        self.window = Some(Box::new(window));
    }

    pub(crate) fn declare_window_column(&mut self, canonical: String) {
        if let Some(window) = &mut self.window {
            window.add_declared(canonical);
        }
    }

    pub(crate) fn prune_window_declarations(&mut self) {
        let Some(mut window) = self.window.take() else {
            return;
        };
        window.retain_declared(|name| self.is_computed(name));
        self.window = Some(window);
    }

    /// Admit all storage owned by this live frame onto `scope`.
    #[doc(hidden)]
    pub fn admit_storage_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        self.frame.admit_storage_in(scope)?;
        if let Some(lead) = &self.lead {
            lead.admit_storage_in(scope)?;
        }
        self.source.admit_storage_in(scope)?;
        for (_, meta) in self.computed.iter() {
            meta.admit_storage_in(scope)?;
        }
        Ok(())
    }

    pub(super) fn clone_for_transaction(&self, budget: &mut MemoryBudget) -> Result<Self> {
        let frame = self.frame.try_clone_in_budget(budget)?;
        let mut scope = budget.scope();
        let (computed, source) = {
            let mut sink = scope.sink("transaction candidate");
            let mut computed = ComputedMap::with_capacity_in(self.computed.len(), &mut sink)?;
            for (name, meta) in self.computed.iter() {
                let forked = meta.fork_in(&mut sink)?;
                computed.try_insert(Arc::clone(name), forked, &mut sink)?;
            }
            let source = self.source.fork_in(&mut sink)?;
            (computed, source)
        };
        let ledger_id = scope.ledger().ledger_id();
        let serving_leases = LedgerLeases::from_one(ledger_id, scope.commit_leased()?);
        Ok(Self {
            frame,
            forming: None,
            computed,
            first_computed: self.first_computed,
            origin: self.origin,
            stale_by: self.stale_by,
            lead: self.lead.clone(),
            source,
            window: self.window.clone(),
            serving_leases,
            column_leases: ColumnLeases::default(),
        })
    }

    pub(super) fn clone_untracked(&self, budget: &mut MemoryBudget) -> Result<Self> {
        self.clone_for_transaction(budget)
    }

    /// Fallible clone sharing copy-on-write column buffers and continuation state within `budget`.
    pub fn try_clone(&self, budget: &mut MemoryBudget) -> Result<Self> {
        let ledger_id = budget.ledger().ledger_id();
        let leases = {
            let mut scope = budget.scope();
            self.admit_storage_in(&mut scope)?;
            scope.commit_leased()?
        };
        let mut cloned = self.clone_for_transaction(budget)?;
        cloned.forming = self
            .forming
            .as_ref()
            .map(|forming| forming.try_clone(budget).map(Box::new))
            .transpose()?;
        cloned.serving_leases.set(ledger_id, leases);
        Ok(cloned)
    }
}

/// Append a new column to `frame` via [`DataFrame::from_admitted_parts`] so shared
/// columns and index storage are held by `frame`'s [`ServingLeases`] rather than
/// permanently pinned onto `budget`.
pub(super) fn append_frame_column_leased(
    frame: &mut DataFrame,
    name: &str,
    col: volas_core::Column,
    budget: &mut MemoryBudget,
) -> Result<()> {
    col.check_layout().map_err(|e| e.with_column(name))?;
    let first_rows = frame.columns().is_empty() && frame.height() == 0;
    let height = if first_rows { col.len() } else { frame.height() };
    if col.len() != height {
        return Err(VolasError::Shape(format!(
            "new column \"{}\" has length {} but frame height is {}",
            name,
            col.len(),
            height
        )));
    }
    let width = frame
        .width()
        .checked_add(1)
        .ok_or_else(|| VolasError::Overflow("frame columns".into()))?;
    let mut scope = budget.scope();
    let (names, columns) = {
        let mut sink = scope.sink("frame columns");
        let mut names = sink.vec(width)?;
        let mut columns = sink.vec(width)?;
        for existing in frame.names() {
            let mut s = sink.string(existing.len())?;
            s.try_push_str(existing, &mut sink)?;
            names.try_push(s, &mut sink)?;
        }
        let mut new_name = sink.string(name.len())?;
        new_name.try_push_str(name, &mut sink)?;
        names.try_push(new_name, &mut sink)?;
        for existing in frame.columns() {
            columns.try_push(existing.clone(), &mut sink)?;
        }
        columns.try_push(col, &mut sink)?;
        (names, columns)
    };
    let index = if first_rows && height > 0 {
        volas_core::Index::positional(height)?
    } else {
        (**frame.index()).clone()
    };
    let next = DataFrame::from_admitted_parts_funded(names, columns, index, &mut scope)?;
    scope.commit();
    *frame = next;
    Ok(())
}

#[cfg(test)]
mod size_tests {
    use super::LiveFrame;

    #[test]
    fn live_frame_fits_python_small_object_budget() {
        // CPython's small-object allocator accepts up to 512 bytes; `PyDataFrame`
        // adds `revision: u64` plus the PyO3/CPython object header (~40-48 B).
        assert!(
            std::mem::size_of::<LiveFrame>() <= 416,
            "LiveFrame grew to {} bytes",
            std::mem::size_of::<LiveFrame>(),
        );
    }

    #[test]
    fn ephemeral_budgets_do_not_accumulate_dead_serving_leases() {
        use volas_core::{BudgetLedgerHandle, Column, DataFrame, MemoryBudget};

        let make_rows = |v: f64| {
            DataFrame::new(
                vec!["close".into(), "volume".into()],
                vec![Column::f64(vec![v]), Column::i64(vec![10])],
                None,
            )
            .unwrap()
        };

        let initial = DataFrame::new(
            vec!["close".into(), "volume".into()],
            vec![Column::f64(vec![1.0, 2.0, 3.0]), Column::i64(vec![1, 2, 3])],
            None,
        )
        .unwrap();
        let mut init_budget = MemoryBudget::tracked();
        let mut live = LiveFrame::new_in_budget(initial, &mut init_budget).unwrap();
        let ast = (*crate::parse("ma:2@close").unwrap()).clone();
        live.install_computed("ma:2@close", ast, Default::default(), &mut init_budget)
            .unwrap();
        drop(init_budget);

        // One long-lived external ledger touches the frame and must keep its lease alive.
        let external_handle = BudgetLedgerHandle::tracked();
        {
            let mut ext_budget = external_handle.open_budget();
            live.append_rows(&make_rows(4.0), &mut ext_budget).unwrap();
            live.refresh_cached(None, &mut ext_budget).unwrap();
        }
        assert!(
            external_handle.committed() > 0,
            "external live ledger must hold serving leases on the frame"
        );

        // Simulate 64 Python-style calls, each creating an ephemeral tracked budget.
        for step in 0..64 {
            let mut b1 = MemoryBudget::tracked();
            live.append_rows(&make_rows(5.0 + step as f64), &mut b1)
                .unwrap();
            drop(b1);

            let mut b2 = MemoryBudget::tracked();
            live.refresh_cached(None, &mut b2).unwrap();
            drop(b2);
        }

        // Only the live external ledger plus at most the last call's ledger may remain.
        assert!(
            live.serving_leases.entries.len() <= 2,
            "dead ephemeral ledgers leaked into serving_leases: {} entries",
            live.serving_leases.entries.len(),
        );
        assert!(
            external_handle.committed() > 0,
            "live external ledger lease was prematurely evicted"
        );

        // Repeated column assignment with ephemeral budgets must stay bounded too.
        let len = live.frame().height();
        for step in 0..32 {
            let mut b = MemoryBudget::tracked();
            let col = Column::f64(vec![step as f64; len]);
            live.assign_column("extra", col, &mut b).unwrap();
            drop(b);
        }
        assert!(
            live.serving_leases.entries.len() <= 2,
            "dead ephemeral ledgers leaked after assign_column: {} entries",
            live.serving_leases.entries.len(),
        );
        assert!(
            external_handle.committed() > 0,
            "live external ledger lease must survive column churn"
        );

        drop(live);
        assert_eq!(
            external_handle.committed(),
            0,
            "dropping the frame must refund the live external ledger"
        );
    }
}
