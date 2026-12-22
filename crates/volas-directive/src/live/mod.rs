//! Live directive execution aggregate root ([`LiveFrame`]), checkpoint history,
//! bounded window retention, and directive namespace ownership.

use std::borrow::Cow;
use std::sync::Arc;

use volas_compute::IndicatorOptions;
use volas_core::budget::{
    try_box, LeaseBag, MemoryBudget, OwnerDescriptor, ReservationHashMap,
};
use volas_core::{DataFrame, PhysicalRow, Result, VolasError};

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
    AnchorView, Anchors, Checkpoint, CheckpointBinding, CheckpointPhase, CheckpointRef,
    GenerationList, History, Reach, ANCHOR_SPACING,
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

/// Cached Compute codec and clock for single-command (`Continuation::Own`)
/// directives, avoiding per-row `typed_codec` reconstruction on the in-place step path.
#[derive(Clone)]
pub(crate) struct CachedCodec {
    pub(crate) codec: volas_compute::IndicatorCodec,
    pub(crate) clock: volas_compute::Clock,
}

impl std::fmt::Debug for CachedCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedCodec")
            .field("clock", &self.clock)
            .finish_non_exhaustive()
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
    pub(crate) anchors: Anchors,
    pub(crate) lost: Option<LostError>,
    pub(crate) first_present: Option<std::num::NonZeroUsize>,
    pub(crate) anchor_schedule: crate::exec_resume::plan::AnchorSchedule,
    pub(crate) cached_codec: Option<CachedCodec>,
}

/// Per-ledger serving leases so refreshing or compacting on one ledger
/// replaces only that ledger's leases (preventing unbounded `LeaseNode`
/// growth and pinned compacted generations) while preserving live leases held
/// for other ledgers (`V-02`).
#[derive(Clone, Default)]
pub(super) struct LedgerLeases {
    bag: LeaseBag,
}

thread_local! {
    static OWNER_SCRATCH: std::cell::RefCell<Vec<OwnerDescriptor>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` with a cleared, thread-local reusable `Vec<OwnerDescriptor>` scratch
/// buffer (falling back to a fresh `Vec` if re-entered). Eliminates repeated
/// `Vec` allocations/reallocations on steady-state same-ledger appends and reads.
pub(super) fn with_owner_scratch<R>(f: impl FnOnce(&mut Vec<OwnerDescriptor>) -> R) -> R {
    struct ClearGuard<'a>(&'a mut Vec<OwnerDescriptor>);
    impl Drop for ClearGuard<'_> {
        fn drop(&mut self) {
            self.0.clear();
            if self.0.capacity() > 256 {
                self.0.shrink_to(256);
            }
        }
    }
    OWNER_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            guard.clear();
            let clear = ClearGuard(&mut guard);
            f(clear.0)
        } else {
            let mut fallback = Vec::new();
            f(&mut fallback)
        }
    })
}

fn sorted_surviving_ids(
    surviving: &[OwnerDescriptor],
) -> Result<Vec<volas_core::budget::OwnerId>> {
    let mut ids = Vec::new();
    ids.try_reserve(surviving.len())
        .map_err(|_| VolasError::allocator_failure(surviving.len(), "surviving owner ids"))?;
    for desc in surviving {
        if !desc.excluded && desc.chargeable_bytes > 0 {
            ids.push(desc.owner_id);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    Ok(ids)
}

fn attach_surviving_from_bag(
    dst: &mut LeaseBag,
    source: &LeaseBag,
    surviving_ids: &[volas_core::budget::OwnerId],
) -> Result<()> {
    if source.is_empty() || surviving_ids.is_empty() {
        return Ok(());
    }
    let mut last_owner = None;
    for handle in source.as_slice() {
        let owner_id = handle.owner_id();
        if last_owner == Some(owner_id) {
            continue;
        }
        last_owner = Some(owner_id);
        if surviving_ids.binary_search(&owner_id).is_ok() {
            dst.attach_for_owner(owner_id, source)?;
        }
    }
    Ok(())
}

impl LedgerLeases {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.bag.is_empty()
    }

    pub(super) fn from_one(leases: LeaseBag) -> Self {
        Self { bag: leases }
    }

    pub(super) fn set(&mut self, ledger_id: usize, leases: LeaseBag) -> Result<()> {
        if self.bag.is_empty() && leases.is_empty() {
            return Ok(());
        }
        self.bag.replace_for_ledger(ledger_id, leases)
    }

    /// Stage a replacement lease table with `ledger_id` updated without mutating
    /// `self`, so publication after an in-place `land()` is infallible.
    pub(super) fn prepared_set(&self, ledger_id: usize, leases: LeaseBag) -> Result<Self> {
        if self.bag.is_empty() && leases.is_empty() {
            return Ok(Self::default());
        }
        let mut next = self.clone();
        next.set(ledger_id, leases)?;
        Ok(next)
    }

    /// Stage a replacement lease table keeping only live foreign leases whose
    /// owners remain in `surviving_owners`, with `ledger_id` updated to `leases`,
    /// without mutating `self` so publication after an in-place `land()` is infallible.
    pub(super) fn prepared_replace_surviving(
        &self,
        ledger_id: usize,
        leases: LeaseBag,
        surviving_owners: &[OwnerDescriptor],
    ) -> Result<Self> {
        if self.bag.is_empty() && leases.is_empty() {
            return Ok(Self::default());
        }
        let mut next = Self::default();
        next.merge_surviving_from(self, Some(ledger_id), surviving_owners)?;
        next.set(ledger_id, leases)?;
        Ok(next)
    }

    pub(super) fn merge_from(&mut self, other: &Self, skip_ledger: Option<usize>) -> Result<()> {
        match skip_ledger {
            Some(skip) => {
                let retained = other.bag.retain_other_ledgers(skip)?;
                self.bag.merge_from(&retained)
            }
            None => self.bag.merge_from(&other.bag),
        }
    }

    /// Merge live leases from `other` (excluding `skip_ledger`) only for owners
    /// present in `surviving`, dropping leases for replaced or compacted storage.
    pub(super) fn merge_surviving_from(
        &mut self,
        other: &Self,
        skip_ledger: Option<usize>,
        surviving: &[OwnerDescriptor],
    ) -> Result<()> {
        if other.bag.is_empty() || surviving.is_empty() {
            return Ok(());
        }
        let source = match skip_ledger {
            Some(skip) => other.bag.retain_other_ledgers(skip)?,
            None => other.bag.clone(),
        };
        if source.is_empty() {
            return Ok(());
        }
        let ids = sorted_surviving_ids(surviving)?;
        attach_surviving_from_bag(&mut self.bag, &source, &ids)
    }
}

/// Per-column serving leases so replacing or refreshing a column replaces only
/// that column's lease while preserving other columns' foreign leases (`V-02`).
#[derive(Clone, Default)]
pub(super) struct ColumnLeases {
    entries: Vec<(Arc<str>, LeaseBag)>,
}

impl ColumnLeases {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn prune_existing(&mut self) {
        let mut i = 0;
        while i < self.entries.len() {
            let _ = self.entries[i].1.prune_dead();
            if self.entries[i].1.is_empty() {
                self.entries.swap_remove(i);
            } else {
                i += 1;
            }
        }
    }

    pub(super) fn set(&mut self, name: &str, mut leases: LeaseBag) {
        if self.entries.is_empty() && leases.is_empty() {
            return;
        }
        self.prune_existing();
        let _ = leases.prune_dead();
        let keep = !leases.is_empty();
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
        if self.entries.is_empty() && other.entries.is_empty() {
            return;
        }
        self.prune_existing();
        if self.entries.is_empty() {
            for (name, leases) in &other.entries {
                let mut cloned = leases.clone();
                let _ = cloned.prune_dead();
                if !cloned.is_empty() {
                    self.entries.push((Arc::clone(name), cloned));
                }
            }
            return;
        }
        let existing_len = self.entries.len();
        for (name, leases) in &other.entries {
            let mut cloned = leases.clone();
            let _ = cloned.prune_dead();
            if cloned.is_empty() {
                continue;
            }
            if !self.entries[..existing_len]
                .iter()
                .any(|(existing, _)| existing.as_ref() == name.as_ref())
            {
                self.entries.push((Arc::clone(name), cloned));
            }
        }
    }

    /// Retain only live foreign column leases whose owners remain in `surviving`.
    pub(super) fn retain_surviving(
        &self,
        skip_ledger: Option<usize>,
        surviving: &[OwnerDescriptor],
    ) -> Result<Self> {
        if self.entries.is_empty() || surviving.is_empty() {
            return Ok(Self::default());
        }
        let ids = sorted_surviving_ids(surviving)?;
        if ids.is_empty() {
            return Ok(Self::default());
        }
        let mut entries = Vec::new();
        for (name, bag) in &self.entries {
            let source = match skip_ledger {
                Some(skip) => bag.retain_other_ledgers(skip)?,
                None => bag.clone(),
            };
            let mut filtered = LeaseBag::empty();
            attach_surviving_from_bag(&mut filtered, &source, &ids)?;
            if !filtered.is_empty() {
                entries
                    .try_reserve(1)
                    .map_err(|_| VolasError::allocator_failure(1, "column leases"))?;
                entries.push((Arc::clone(name), filtered));
            }
        }
        Ok(Self { entries })
    }
}

/// Cold, lazily boxed map of cached directive metadata so plain [`LiveFrame`]s
/// stay compact enough for CPython's 512-byte small-object allocator.
#[derive(Default)]
pub(super) struct ComputedMap(Option<Box<ReservationHashMap<Arc<str>, ComputedMeta>>>);

impl ComputedMap {
    pub(super) fn from_map(map: ReservationHashMap<Arc<str>, ComputedMeta>) -> Result<Self> {
        if map.is_empty() {
            Ok(Self(None))
        } else {
            Ok(Self(Some(try_box(map, "computed metadata")?)))
        }
    }

    pub(super) fn with_capacity_in(capacity: usize, budget: &MemoryBudget) -> Result<Self> {
        if capacity == 0 {
            Ok(Self(None))
        } else {
            let map = ReservationHashMap::try_with_capacity(capacity, budget, "computed metadata")?;
            Ok(Self(Some(try_box(map, "computed metadata")?)))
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
        budget: &MemoryBudget,
    ) -> Result<Option<ComputedMeta>> {
        let map = match &mut self.0 {
            Some(map) => map,
            None => {
                let fresh = ReservationHashMap::try_with_capacity(1, budget, "computed metadata")?;
                self.0.insert(try_box(fresh, "computed metadata")?)
            }
        };
        map.try_insert(key, value)
    }
}

/// Concrete live frame combining a pure tabular [`DataFrame`] with cached directive
/// metadata, source generations, lead history, optional forming period, and optional
/// bounded window retention.
pub struct LiveFrame {
    pub(super) frame: DataFrame,
    pub(super) forming: Option<Box<volas_time::FormingBar>>,
    pub(super) computed: ComputedMap,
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
        let mut budget = MemoryBudget::try_tracked()?;
        Self::new_in_budget(frame, &mut budget)
    }

    pub fn new_in_budget(
        frame: DataFrame,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        Self::new_funded(frame, budget)
    }

    pub(super) fn new_funded(
        frame: DataFrame,
        budget: &MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        let ledger_id = budget.ledger_id();
        let leases = with_owner_scratch(|owners| {
            frame.collect_owners(owners)?;
            LeaseBag::admit_owners(owners.iter().copied(), budget, "live frame storage")
        })?;
        let mut live = Self::new_untracked_in(frame, budget)?;
        live.serving_leases.set(ledger_id, leases)?;
        Ok(live)
    }

    fn new_untracked_in(frame: DataFrame, budget: &MemoryBudget) -> Result<Self> {
        let mut res = budget.try_reserve(0, "source directory")?;
        let source = generation::SourceDirectory::new_in(0..frame.height(), &mut res)?;
        drop(res);
        let live = Self {
            frame,
            forming: None,
            computed: ComputedMap::default(),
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

    pub(crate) fn set_window_in(
        &mut self,
        mut window: WindowState,
        budget: &MemoryBudget,
    ) -> Result<()> {
        if window.declared().is_empty() && !self.computed.is_empty() {
            let cached: Vec<String> = self
                .frame
                .names()
                .iter()
                .filter(|n| self.is_computed(n))
                .cloned()
                .collect();
            window.set_declared_in(cached, budget)?;
        }
        self.window = Some(try_box(window, "window state")?);
        Ok(())
    }

    pub(crate) fn declare_window_column_in(
        &mut self,
        canonical: String,
        budget: &MemoryBudget,
    ) -> Result<()> {
        if let Some(window) = &mut self.window {
            window.add_declared_in(canonical, budget)?;
        }
        Ok(())
    }

    pub(crate) fn prune_window_declarations_in(&mut self, budget: &MemoryBudget) -> Result<()> {
        let Some(mut window) = self.window.take() else {
            return Ok(());
        };
        let res = window.retain_declared_in(|name| self.is_computed(name), budget);
        self.window = Some(window);
        res
    }

    /// Collect all AR7 backing-storage owner descriptors owned by this live frame.
    #[doc(hidden)]
    pub fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        self.frame.collect_owners(out)?;
        self.collect_non_frame_owners(out)
    }

    /// Collect all AR7 backing-storage owner descriptors outside `self.frame`.
    pub(super) fn collect_non_frame_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        if let Some(forming) = &self.forming {
            forming.collect_owners(out)?;
        }
        if let Some(lead) = &self.lead {
            lead.collect_owners(out)?;
        }
        self.source.collect_owners(out)?;
        if let Some(window) = &self.window {
            window.collect_owners(out)?;
        }
        for (_, meta) in self.computed.iter() {
            meta.collect_owners(out)?;
        }
        Ok(())
    }

    /// Acquire cross-ledger serving leases for all backing owners of this live frame.
    pub(super) fn admit_on(&self, budget: &MemoryBudget, role: &'static str) -> Result<LeaseBag> {
        with_owner_scratch(|owners| {
            self.collect_owners(owners)?;
            LeaseBag::admit_owners(owners.iter().copied(), budget, role)
        })
    }

    pub(super) fn clone_for_transaction(&self, budget: &MemoryBudget) -> Result<Self> {
        let frame = self.frame.try_clone_funded(budget)?;
        let mut res = budget.try_reserve(0, "transaction candidate")?;
        let mut computed = ComputedMap::with_capacity_in(self.computed.len(), budget)?;
        for (name, meta) in self.computed.iter() {
            let forked = meta.fork_in(&mut res)?;
            computed.try_insert(Arc::clone(name), forked, budget)?;
        }
        let source = self.source.fork_in(&mut res)?;
        drop(res);
        Ok(Self {
            frame,
            forming: None,
            computed,
            origin: self.origin,
            stale_by: self.stale_by,
            lead: self.lead.clone(),
            source,
            window: self
                .window
                .as_ref()
                .map(|w| try_box(w.as_ref().clone(), "window state"))
                .transpose()?,
            serving_leases: LedgerLeases::default(),
            column_leases: ColumnLeases::default(),
        })
    }

    /// Fallible clone sharing copy-on-write column buffers and continuation state within `budget`.
    pub fn try_clone(&self, budget: &mut MemoryBudget) -> Result<Self> {
        let ledger_id = budget.ledger_id();
        let leases = self.admit_on(budget, "live frame clone")?;
        let mut cloned = self.clone_for_transaction(budget)?;
        cloned.forming = self
            .forming
            .as_ref()
            .map(|forming| {
                let mut b = budget.clone();
                forming.try_clone(&mut b).map(Box::new)
            })
            .transpose()?;
        cloned.serving_leases.set(ledger_id, leases)?;
        Ok(cloned)
    }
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
        use volas_core::budget::MemoryBudget;
        use volas_core::{Column, DataFrame};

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
        let external_budget = MemoryBudget::tracked();
        {
            let mut ext_budget = external_budget.clone();
            live.append_rows(&make_rows(4.0), &mut ext_budget).unwrap();
            live.refresh_cached(None, &mut ext_budget).unwrap();
        }
        assert!(
            external_budget.report().reserved_bytes > 0,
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

        let assert_exact_clone_footprint = |live: &LiveFrame, label: &str| {
            let mut measure = MemoryBudget::tracked_with_quantum(1);
            let measured = live.try_clone(&mut measure).unwrap();
            let peak = measure.report().peak_reserved_bytes;
            let reserved = measure.report().reserved_bytes;
            assert!(reserved > 0, "{label}: live frame must reserve bytes on clone");
            drop(measured);
            assert_eq!(
                measure.report().reserved_bytes,
                0,
                "{label}: dropping measured clone must reclaim all bytes"
            );

            let mut tight = MemoryBudget::with_cap_and_quantum(peak.saturating_sub(1), 1);
            assert!(
                matches!(
                    live.try_clone(&mut tight),
                    Err(volas_core::VolasError::Memory(_))
                ),
                "{label}: clone below exact live footprint must be refused"
            );
            assert_eq!(
                tight.report().reserved_bytes,
                0,
                "{label}: refused clone must leave zero reserved bytes"
            );

            let mut probe_budget = MemoryBudget::with_cap_and_quantum(peak, 1);
            let cloned = live.try_clone(&mut probe_budget).unwrap();
            assert_eq!(
                probe_budget.report().reserved_bytes,
                reserved,
                "{label}: fresh capped budget must match exact live footprint"
            );
            drop(cloned);
            assert_eq!(
                probe_budget.report().reserved_bytes,
                0,
                "{label}: dropping probed clone must reclaim all bytes"
            );
        };

        // Dead ephemeral ledgers must not inflate the frame's live serving footprint.
        assert_exact_clone_footprint(&live, "after 64 ephemeral append+refresh rounds");
        assert!(
            external_budget.report().reserved_bytes > 0,
            "live external ledger lease was prematurely evicted"
        );

        // Admit the surviving post-append columns (`close`, `volume`) on the live
        // external ledger so its lease on surviving storage must persist across
        // ephemeral column churn on `"extra"`.
        {
            let mut ext_budget = external_budget.clone();
            live.append_rows(&make_rows(100.0), &mut ext_budget).unwrap();
        }

        // Repeated column assignment with ephemeral budgets must stay bounded too.
        let len = live.frame().height();
        for step in 0..32 {
            let mut b = MemoryBudget::tracked();
            let col = Column::f64(vec![step as f64; len]);
            live.assign_column("extra", col, &mut b).unwrap();
            drop(b);
        }
        assert_exact_clone_footprint(&live, "after 32 ephemeral assign_column rounds");
        assert!(
            external_budget.report().reserved_bytes > 0,
            "live external ledger lease must survive column churn"
        );

        drop(live);
        assert_eq!(
            external_budget.report().reserved_bytes,
            0,
            "dropping the frame must refund the live external ledger"
        );
    }
}
