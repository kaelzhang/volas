//! Live directive execution aggregate root ([`LiveFrame`]), checkpoint history,
//! bounded window retention, and directive namespace ownership.

use std::borrow::Cow;
use std::sync::Arc;

use volas_compute::IndicatorOptions;
use volas_core::materialization::BudgetScope;
use volas_core::{
    DataFrame, MemoryBudget, PhysicalRow, Result, SeededHashMap, ServingLeases, VolasError,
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
pub struct LiveFrame {
    pub(super) frame: DataFrame,
    pub(super) forming: Option<Box<volas_time::FormingBar>>,
    pub(super) computed: SeededHashMap<Arc<str>, ComputedMeta>,
    pub(super) first_computed: Option<usize>,
    pub(super) origin: usize,
    pub(super) stale_by: StaleCause,
    lead: Option<lead::Lead>,
    source: generation::SourceDirectory,
    pub(super) window: Option<Box<WindowState>>,
    pub(super) serving_leases: ServingLeases,
    pub(super) column_leases: ServingLeases,
}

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
        Self::new_in_budget(frame, &mut MemoryBudget::unbounded())
    }

    pub fn new_in_budget(
        frame: DataFrame,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        let mut scope = budget.scope();
        frame.admit_storage_in(&mut scope)?;
        let mut live = Self::new_untracked_in(frame, &mut scope)?;
        live.serving_leases = scope.commit_leased();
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
            computed: SeededHashMap::default(),
            first_computed: None,
            origin: 0,
            stale_by: StaleCause::Append,
            lead: None,
            source,
            window: None,
            serving_leases: ServingLeases::default(),
            column_leases: ServingLeases::default(),
        };
        namespace::validate_schema(&live)?;
        Ok(live)
    }

    #[cfg(test)]
    pub(crate) fn with_window(frame: DataFrame, window: WindowState) -> Result<Self> {
        let mut budget = MemoryBudget::unbounded();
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
        for meta in self.computed.values() {
            meta.admit_storage_in(scope)?;
        }
        Ok(())
    }

    pub(super) fn clone_for_transaction(&self, budget: &mut MemoryBudget) -> Result<Self> {
        let frame = self.frame.try_clone_in_budget(budget)?;
        let mut scope = budget.scope();
        let mut computed = SeededHashMap::default();
        let source = {
            let mut sink = scope.sink("transaction candidate");
            for (name, meta) in &self.computed {
                computed.insert(Arc::clone(name), meta.fork_in(&mut sink)?);
            }
            self.source.fork_in(&mut sink)?
        };
        let serving_leases = scope.commit_leased();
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
            column_leases: ServingLeases::default(),
        })
    }

    pub(super) fn clone_untracked(&self, budget: &mut MemoryBudget) -> Result<Self> {
        self.clone_for_transaction(budget)
    }

    /// Fallible clone sharing copy-on-write column buffers and continuation state within `budget`.
    pub fn try_clone(&self, budget: &mut MemoryBudget) -> Result<Self> {
        let leases = {
            let mut scope = budget.scope();
            self.admit_storage_in(&mut scope)?;
            scope.commit_leased()
        };
        let mut cloned = self.clone_for_transaction(budget)?;
        cloned.forming = self
            .forming
            .as_ref()
            .map(|forming| forming.try_clone(budget).map(Box::new))
            .transpose()?;
        cloned.serving_leases = leases;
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
            names.try_push(existing.clone(), &mut sink)?;
        }
        names.try_push(name.to_owned(), &mut sink)?;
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
    let next = DataFrame::from_admitted_parts(names, columns, index, &mut scope)?;
    scope.commit();
    *frame = next;
    Ok(())
}
