//! Bounded rolling-window retention (`WindowState`), lookback declarations,
//! bounded-window directive admission, hidden-margin column preparation, and
//! absolute-origin admission.

use volas_compute::IndicatorOptions;
use volas_core::budget::{
    try_alloc_exact_string, try_alloc_exact_vec, LeaseBag, MemoryBudget, MemoryReservation,
    OwnerDescriptor, TrackedHandle,
};
use volas_core::{Column, DataFrame, PhysicalRow, Result, VolasError};

use super::history::History;
use super::{
    BoundRejection, BoundRejectionKind, BoundedError, DeclarableConflict,
    DeclarableConflictKind, LiveFrame,
};
use crate::types::Ast;

#[inline]
fn declared_bytes(declared: &Vec<String>) -> u64 {
    (declared.capacity() as u128)
        .saturating_mul(std::mem::size_of::<String>() as u128)
        .saturating_add(declared.iter().map(|s| s.capacity() as u128).sum::<u128>())
        .min(u64::MAX as u128) as u64
}

fn alloc_declared_handle<'a>(
    count: usize,
    items: impl Iterator<Item = &'a str>,
    budget: &MemoryBudget,
    role: &'static str,
) -> Result<Option<TrackedHandle<Vec<String>>>> {
    if count == 0 {
        return Ok(None);
    }
    let mut res = budget.try_reserve(0, role)?;
    let mut out = try_alloc_exact_vec::<String>(count, &mut res, role)?;
    for item in items {
        let mut owned = match try_alloc_exact_string(item.len(), &mut res, role) {
            Ok(s) => s,
            Err(err) => {
                drop(out);
                drop(res);
                return Err(err);
            }
        };
        owned.push_str(item);
        out.push(owned);
    }
    let bytes = declared_bytes(&out);
    let child = match res.carve_retained(bytes, role) {
        Ok(c) => c,
        Err(err) => {
            drop(out);
            drop(res);
            return Err(err);
        }
    };
    let handle = TrackedHandle::try_new(out, child, bytes, role)?;
    drop(res);
    Ok(Some(handle))
}

/// A bounded frame's retention configuration.
#[derive(Clone, Debug)]
pub(crate) struct WindowState {
    /// The output window M — the logical row count once warmed.
    window: usize,
    /// The hidden margin (`max_lookback`), shared by evaluation and continuation.
    lookback: usize,
    /// The rows retained after a drop: `window.max(2) + lookback`.
    capacity: usize,
    /// The physical row count that triggers a drop: twice the capacity.
    bound: usize,
    /// The columns the frame keeps by declaration (canonical names), shared O(1) on clone.
    declared: Option<TrackedHandle<Vec<String>>>,
}

impl PartialEq for WindowState {
    fn eq(&self, other: &Self) -> bool {
        self.window == other.window
            && self.lookback == other.lookback
            && self.capacity == other.capacity
            && self.bound == other.bound
            && self.declared() == other.declared()
    }
}

impl Eq for WindowState {}

impl WindowState {
    /// Construct the retention of a `window`-row frame with a `lookback`-row margin.
    pub fn new(window: usize, lookback: usize) -> Result<Self> {
        Self::check_positive(window)?;
        let too_large = || {
            VolasError::Value(format!(
                "window={window} with lookback={lookback} is too large: the frame could not \
                 count the rows it retains"
            ))
        };
        let capacity = window.max(2).checked_add(lookback).ok_or_else(too_large)?;
        let bound = capacity.checked_mul(2).ok_or_else(too_large)?;
        Ok(Self {
            window,
            lookback,
            capacity,
            bound,
            declared: None,
        })
    }

    pub fn check_positive(window: usize) -> Result<()> {
        if window == 0 {
            return Err(VolasError::Value("window must be a positive integer".into()));
        }
        Ok(())
    }

    /// Construct a restored retention with its `declared` columns.
    #[allow(dead_code)]
    pub fn restored(window: usize, lookback: usize, declared: Vec<String>) -> Result<Self> {
        let mut state = Self::new(window, lookback)?;
        if !declared.is_empty() {
            let bytes = declared_bytes(&declared);
            state.declared = Some(TrackedHandle::try_new_untracked(
                declared,
                bytes,
                "window declarations",
            )?);
        }
        Ok(state)
    }

    /// Construct a restored retention while retaining the budget owner of `declared`.
    pub fn restored_admitted(
        window: usize,
        lookback: usize,
        declared: Vec<String>,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        let bytes = declared_bytes(&declared);
        let mut state = match Self::new(window, lookback) {
            Ok(s) => s,
            Err(err) => {
                drop(declared);
                res.shrink(bytes);
                return Err(err);
            }
        };
        if declared.is_empty() {
            drop(declared);
            res.shrink(bytes);
            return Ok(state);
        }
        let child = match res.carve_retained(bytes, "decoded window declarations") {
            Ok(c) => c,
            Err(err) => {
                drop(declared);
                res.shrink(bytes);
                return Err(err);
            }
        };
        state.declared = Some(TrackedHandle::try_new(
            declared,
            child,
            bytes,
            "decoded window declarations",
        )?);
        Ok(state)
    }

    /// Construct a bounded window whose margin is the largest lookback or resume reach
    /// across a non-empty list of directive strings.
    pub fn from_directives<'a>(
        window: usize,
        directives: impl IntoIterator<Item = &'a str>,
    ) -> std::result::Result<Self, BoundedError> {
        let _ = Self::new(window, 0)?;
        let mut max = 0usize;
        let mut any = false;
        for d in directives {
            any = true;
            let node = crate::parse(d)?;
            max = max.max(Self::declared_margin(&node));
        }
        if !any {
            return Err(BoundedError::EmptyDirectives);
        }
        Ok(Self::new(window, max)?)
    }

    /// Lookback margin derived from a declared directive at bounded-frame construction
    /// (`lookback.max(resume)`). Intentionally includes `resume` for every history class
    /// so the frame's hidden margin covers both evaluation lookback and forming-row
    /// replacement reach; see [`Self::kept_margin`] for post-construction admission.
    fn declared_margin(node: &Ast) -> usize {
        let reach = crate::lookback::reach(node);
        reach.lookback.max(reach.resume)
    }

    /// Lookback margin required to keep `node` on an already-configured bounded frame.
    /// Intentionally differs from [`Self::declared_margin`]: recursive directives require
    /// `lookback.max(resume)` so compaction checkpoints survive forming-row replacement,
    /// whereas non-recursive directives (`Window`/`Accumulating`/`Counted`) can restart
    /// from the retained window and only require `reach.lookback`.
    pub fn kept_margin(node: &Ast) -> usize {
        let reach = crate::lookback::reach(node);
        if reach.history.recursive() {
            Self::declared_margin(node)
        } else {
            reach.lookback
        }
    }

    /// Verify that `node` fits within this window's lookback margin, returning a
    /// structured [`BoundedError::KeptMarginExceeded`] on failure.
    pub(super) fn check_kept_structured(
        &self,
        node: &Ast,
        text: &str,
    ) -> std::result::Result<(), BoundedError> {
        let required = Self::kept_margin(node);
        if required > self.lookback {
            return Err(BoundedError::KeptMarginExceeded {
                text: text.to_owned(),
                kept: self.lookback,
                required,
            });
        }
        Ok(())
    }

    /// Verify that `node` fits within this window's lookback margin.
    pub fn check_kept(&self, node: &Ast, text: &str) -> Result<()> {
        self.check_kept_structured(node, text).map_err(VolasError::from)
    }

    /// The columns the frame keeps by declaration (canonical names).
    pub fn declared(&self) -> &[String] {
        self.declared.as_deref().map_or(&[], Vec::as_slice)
    }

    pub(crate) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        if let Some(handle) = &self.declared {
            out.try_reserve(1)
                .map_err(|_| VolasError::allocator_failure(1, "window owner descriptors"))?;
            out.push(handle.descriptor());
        }
        Ok(())
    }

    /// Replace declared columns under `budget`.
    pub(crate) fn set_declared_in(
        &mut self,
        declared: Vec<String>,
        budget: &MemoryBudget,
    ) -> Result<()> {
        self.declared = alloc_declared_handle(
            declared.len(),
            declared.iter().map(String::as_str),
            budget,
            "window declarations",
        )?;
        Ok(())
    }

    /// Record a canonical column name in the window's declared list if absent, funded on `budget`.
    pub(crate) fn add_declared_in(
        &mut self,
        name: String,
        budget: &MemoryBudget,
    ) -> Result<()> {
        let current = self.declared();
        if current.iter().any(|existing| existing == &name) {
            return Ok(());
        }
        self.declared = alloc_declared_handle(
            current.len() + 1,
            current
                .iter()
                .map(String::as_str)
                .chain(std::iter::once(name.as_str())),
            budget,
            "window declarations",
        )?;
        Ok(())
    }

    /// Retain only declared columns that satisfy `keep`, reallocating under `budget` if any drop.
    pub(crate) fn retain_declared_in(
        &mut self,
        mut keep: impl FnMut(&str) -> bool,
        budget: &MemoryBudget,
    ) -> Result<()> {
        let current = self.declared();
        if current.is_empty() {
            return Ok(());
        }
        if current.len() <= 64 {
            let mut mask = 0u64;
            let mut kept = 0usize;
            for (idx, name) in current.iter().enumerate() {
                if keep(name.as_str()) {
                    mask |= 1u64 << idx;
                    kept += 1;
                }
            }
            if kept == current.len() {
                return Ok(());
            }
            if kept == 0 {
                self.declared = None;
                return Ok(());
            }
            self.declared = alloc_declared_handle(
                kept,
                current
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| (mask >> idx) & 1 == 1)
                    .map(|(_, name)| name.as_str()),
                budget,
                "window declarations",
            )?;
            return Ok(());
        }
        let mut res = budget.try_reserve(0, "window declarations")?;
        let mut kept_indices =
            try_alloc_exact_vec::<usize>(current.len(), &mut res, "window declarations")?;
        for (idx, name) in current.iter().enumerate() {
            if keep(name.as_str()) {
                kept_indices.push(idx);
            }
        }
        if kept_indices.len() == current.len() {
            drop(kept_indices);
            drop(res);
            return Ok(());
        }
        if kept_indices.is_empty() {
            drop(kept_indices);
            drop(res);
            self.declared = None;
            return Ok(());
        }
        let next = alloc_declared_handle(
            kept_indices.len(),
            kept_indices.iter().map(|&idx| current[idx].as_str()),
            budget,
            "window declarations",
        );
        drop(kept_indices);
        drop(res);
        self.declared = next?;
        Ok(())
    }

    /// The output window M — the logical row count once warmed.
    #[inline]
    pub fn window(&self) -> usize {
        self.window
    }

    /// The hidden margin (`max_lookback`), shared by evaluation and continuation.
    #[inline]
    pub fn lookback(&self) -> usize {
        self.lookback
    }

    /// The rows retained after a drop: `window.max(2) + lookback`.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub(super) fn compaction_keep(&self, height: usize) -> Option<usize> {
        (height >= self.bound).then_some(self.capacity)
    }

    /// The window and its margin, `window + lookback` rows.
    #[allow(dead_code)]
    #[inline]
    pub fn window_and_margin(&self) -> usize {
        self.window + self.lookback
    }

    /// Visible `(phys_start, visible_len)` within a physical frame of `height` rows.
    #[inline]
    pub(crate) fn visible_phys_span(&self, height: usize) -> (PhysicalRow, usize) {
        let len = height.min(self.window);
        (PhysicalRow(height - len), len)
    }

    /// The exclusive end must fit in a row number and, for carried state, a float64 word.
    #[inline]
    pub fn admit_origin(origin: usize, height: usize, carried: bool) -> Result<usize> {
        let end = origin.checked_add(height).ok_or_else(|| origin_overflow(origin, height))?;
        if end as u64 > volas_core::numeric::F64_EXACT_INT && carried {
            return Err(carried_origin_overflow(origin, height));
        }
        Ok(end)
    }

    /// Validate a restored window state against the frame's height and cached columns.
    #[allow(dead_code)]
    pub fn admit_restored<'a>(
        &self,
        height: usize,
        cached: impl IntoIterator<Item = (&'a str, &'a Ast)>,
        is_computed: impl Fn(&str) -> bool,
    ) -> Result<()> {
        let refuse = |why: String| VolasError::Value(format!("the window state is not the frame's own: {why}"));
        for (name, node) in cached {
            if let Err(BoundedError::KeptMarginExceeded { kept, required, .. }) =
                self.check_kept_structured(node, name)
            {
                return Err(refuse(format!(
                    "it keeps {kept} rows before each row, and the cached column '{name}' reads {required}",
                )));
            }
        }
        let mut seen = volas_core::SeededHashSet::default();
        for name in self.declared() {
            if !is_computed(name) {
                return Err(refuse(format!("it declares '{name}', which is no cached column")));
            }
            if !seen.insert(name.as_str()) {
                return Err(refuse(format!("it declares '{name}' twice")));
            }
        }
        if height >= self.bound {
            return Err(refuse(format!("it holds {height} rows, at or past its drop bound of {}", self.bound)));
        }
        Ok(())
    }
}

#[cold]
#[inline(never)]
fn origin_overflow(origin: usize, height: usize) -> VolasError {
    VolasError::Overflow(format!("{height} rows at position {origin} exceed the absolute row limit"))
}

#[cold]
#[inline(never)]
fn carried_origin_overflow(origin: usize, height: usize) -> VolasError {
    VolasError::Overflow(format!("{height} rows at position {origin} exceed the float64-exact absolute row limit (2^53)"))
}

/// Lookback configuration for a bounded [`LiveFrame`]: either an explicit
/// hidden-margin row count or a non-empty list of directive strings whose
/// warm-up and resume reach determine the margin and which are materialized as
/// declared computed columns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoundedLookback {
    /// An explicit hidden-margin row count (`0` keeps no margin beyond the window).
    Count(usize),
    /// Declared directive strings whose largest lookback or resume reach sets the margin.
    Directives(Vec<String>),
}

/// Validated construction options for a bounded [`LiveFrame`], pairing a
/// rolling output window with its lookback bound, indicator options, and
/// optional requirement that at least one declared entry is a computed
/// directive rather than a plain data column.
#[derive(Clone, Debug)]
pub struct BoundedOptions {
    state: WindowState,
    declared: Vec<String>,
    options: IndicatorOptions,
    require_directive: bool,
}

impl BoundedOptions {
    /// Validate a bounded-window configuration before touching frame data.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - `window` is `0` (`"window must be a positive integer"`),
    /// - `lookback` is [`BoundedLookback::Directives`] with an empty list,
    /// - any directive string fails to parse, or
    /// - `window` and the derived/explicit margin overflow retention bounds.
    pub fn new(
        window: usize,
        lookback: BoundedLookback,
        options: IndicatorOptions,
    ) -> std::result::Result<Self, BoundedError> {
        let (state, declared) = match lookback {
            BoundedLookback::Count(count) => (WindowState::new(window, count)?, Vec::new()),
            BoundedLookback::Directives(inds) => {
                let state =
                    WindowState::from_directives(window, inds.iter().map(String::as_str))?;
                (state, inds)
            }
        };
        Ok(Self {
            state,
            declared,
            options,
            require_directive: false,
        })
    }

    /// Validate a bounded-window configuration whose lookback margin is derived
    /// from `declared` directive strings.
    pub fn from_directives(
        window: usize,
        declared: &[&str],
        options: IndicatorOptions,
    ) -> Result<Self> {
        Self::new(
            window,
            BoundedLookback::Directives(declared.iter().map(|s| (*s).to_owned()).collect()),
            options,
        ).map_err(VolasError::from)
    }

    /// Enforce that at least one declared entry binds to a computed directive
    /// on an optional [`BoundedOptions`], rejecting `None` or an empty declaration
    /// list with [`BoundedError::MissingDirectiveDeclaration`].
    pub fn require_directive_in(
        bounds: &mut Option<Self>,
    ) -> std::result::Result<(), BoundedError> {
        let bounds = bounds
            .as_mut()
            .filter(|bounds| !bounds.declared.is_empty())
            .ok_or(BoundedError::MissingDirectiveDeclaration)?;
        bounds.require_directive = true;
        Ok(())
    }
}

impl LiveFrame {
    /// Construct a bounded [`LiveFrame`] that keeps the last `window` logical rows
    /// plus the hidden lookback margin derived from `declared`. Commits the resulting
    /// frame's resident bytes to `budget`.
    ///
    /// A bounded frame exposes at most `window` logical rows via
    /// [`LiveFrame::visible_view`], while retaining an additional hidden margin
    /// equal to the largest lookback or replacement-row resume reach across
    /// `declared` (and compacting the head whenever physical rows reach the drop
    /// bound `2 * (window.max(2) + margin)`). Every non-data directive in
    /// `declared` is materialized as a cached computed column under `options` and
    /// registered as a declared window column.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - `window` is `0` (`VolasError::Value`),
    /// - `declared` is empty (`VolasError::Value`),
    /// - `frame` contains conflicting column directive identities (`VolasError::Value`),
    /// - any directive in `declared` fails to parse or bind (`DirectiveError::Parse` /
    ///   `DirectiveError::Directive` / `VolasError::ColumnNotFound`),
    /// - a declared directive exceeds the derived margin (`VolasError::Value`),
    /// - a declared directive's canonical column name matches or shares directive
    ///   identity with a data column of `frame` (`VolasError::Value`),
    /// - evaluating or caching a declared directive fails, or
    /// - `budget` refuses an allocation during caching or initial head compaction
    ///   (`VolasError::Memory`).
    pub fn bounded(
        frame: DataFrame,
        window: usize,
        declared: &[&str],
        options: IndicatorOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let spec = BoundedOptions::from_directives(window, declared, options)?;
        Self::bounded_with(frame, spec, budget).map_err(VolasError::from)
    }

    /// Construct a bounded [`LiveFrame`] from pre-validated [`BoundedOptions`]
    /// (supporting either declared directives or an explicit lookback row count
    /// and optional directive-declaration requirement).
    pub fn bounded_with(
        frame: DataFrame,
        options: BoundedOptions,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, BoundedError> {
        Self::new_funded(frame, budget)?.into_bounded_in_budget(options, budget)
    }

    /// Apply pre-validated [`BoundedOptions`] to an existing [`LiveFrame`],
    /// installing the window, materializing declared directives, and running
    /// initial compaction if past the drop bound.
    pub fn into_bounded_in_budget(
        mut self,
        BoundedOptions {
            state,
            declared,
            options,
            require_directive,
        }: BoundedOptions,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, BoundedError> {
        self.install_window_structured(state, budget)?;
        let mut res = budget.try_reserve(0, "bounded declared directives")?;
        let mut nodes = try_alloc_exact_vec::<(String, Ast)>(
            declared.len(),
            &mut res,
            "bounded declared directives",
        )?;
        for text in &declared {
            let parsed = crate::parse(text)?;
            let node = super::bind_live_frame(&self, &parsed)?;
            if matches!(node.node(), crate::types::Node::Data(_)) {
                continue;
            }
            if let Some(w) = self.window.as_ref() {
                w.check_kept_structured(&node, text)?;
            }
            let storage = crate::stringify(&node);
            self.check_declarable(&storage, text)?;
            nodes.push((storage, node));
        }
        if require_directive && nodes.is_empty() {
            drop(nodes);
            drop(res);
            return Err(BoundedError::MissingDirectiveDeclaration);
        }
        for (canonical, node) in nodes.as_slice() {
            if self.is_computed(canonical) {
                self.require_cached_options(canonical, options)?;
            } else {
                self.install_computed_funded(canonical, node.clone(), options, budget)?;
            }
            self.declare_window_column_in(canonical.clone(), budget)?;
        }
        drop(nodes);
        drop(res);
        self.maybe_compact_funded(budget)?;
        Ok(self)
    }

    fn check_declarable(
        &self,
        canonical: &str,
        text: &str,
    ) -> std::result::Result<(), DeclarableConflict> {
        let Some(actual) = super::namespace::data_column_label(self, canonical, true) else {
            return Ok(());
        };
        Err(DeclarableConflict {
            text: text.to_owned(),
            canonical: canonical.to_owned(),
            kind: if actual == canonical {
                DeclarableConflictKind::ExactName
            } else {
                DeclarableConflictKind::SharedDirectiveIdentity
            },
            data_column: actual.to_owned(),
        })
    }

    fn install_window_structured(
        &mut self,
        state: WindowState,
        budget: &MemoryBudget,
    ) -> std::result::Result<(), BoundedError> {
        for name in self.frame.names() {
            if let Some(directive) = self.computed_directive(name) {
                state.check_kept_structured(directive, name)?;
            }
        }
        let mut tx = super::transaction::FrameTransaction::begin(self, budget)?;
        let candidate = tx.candidate_mut();
        let retained_start = candidate.retained_start();
        let mut res = budget.try_reserve(0, "window checkpoint")?;
        for name in candidate.frame.names() {
            if let Some(meta) = candidate.computed.get_mut(name.as_str()) {
                if meta.checkpoint.is_none()
                    && meta.lost.is_none()
                    && meta.since < retained_start
                {
                    if let (Some(st), Some(binding)) = (&meta.state, &meta.state_binding) {
                        if candidate.source.proves_binding(binding) {
                            if let Ok(cp) = super::Checkpoint::with_state(
                                binding.clone(),
                                std::sync::Arc::clone(st),
                            ) {
                                meta.checkpoint =
                                    Some(cp.try_new_ref(&mut res, "window checkpoint")?);
                            }
                        }
                    }
                }
            }
        }
        drop(res);
        candidate.set_window_in(state, budget)?;
        let _ = tx.publish();
        Ok(())
    }

    /// Install a bounded [`WindowState`], verify every already-cached computed column fits
    /// within its lookback margin.
    #[allow(dead_code)]
    pub(crate) fn install_window(
        &mut self,
        state: WindowState,
        budget: &MemoryBudget,
    ) -> Result<()> {
        self.install_window_structured(state, budget)
            .map_err(VolasError::from)
    }

    /// Verify that `node` fits within this frame's bounded lookback margin (no-op when unbounded).
    pub fn check_kept(&self, node: &Ast, text: &str) -> Result<()> {
        match self.window.as_ref() {
            Some(w) => w.check_kept(node, text),
            None => Ok(()),
        }
    }

    /// Check whether a directive requested after construction can be computed on-demand
    /// on this frame, returning a structured [`BoundRejection`] if refused.
    pub fn check_bound_admission(
        &self,
        bound: &Ast,
        text: &str,
    ) -> std::result::Result<(), BoundRejection> {
        let Some(w) = self.window.as_ref() else {
            return Ok(());
        };
        let reach = crate::lookback::reach(bound);
        let kind = match reach.history {
            History::Window if reach.lookback <= w.lookback() => return Ok(()),
            History::Window => BoundRejectionKind::WindowLookback {
                required: reach.lookback,
                kept: w.lookback(),
            },
            History::Accumulating => BoundRejectionKind::Accumulating,
            History::Counted => BoundRejectionKind::Counted,
            History::Recursive => BoundRejectionKind::Recursive {
                capacity: w.capacity(),
            },
        };
        let canonical = crate::stringify(bound);
        let is_declared = self.is_computed(&canonical);
        Err(BoundRejection {
            text: text.to_owned(),
            kind,
            canonical,
            is_declared,
            window: w.window(),
        })
    }

    /// Prepare a whole-column assignment over visible rows, returning the physical column
    /// and the number of leading hidden-margin rows whose raw history is preserved.
    ///
    /// An unbounded frame stores `values` as they are. A windowed frame writes its visible
    /// rows only: its hidden margin keeps the history it holds — an existing column's own
    /// values converted losslessly into `values.dtype()` (including exact numeric
    /// narrowing) — or, for a new column, missing values.
    pub fn prepare_whole_column(
        &self,
        name: &str,
        values: Column,
        budget: &mut MemoryBudget,
    ) -> Result<(Column, usize)> {
        self.prepare_whole_column_funded(name, values, budget)
    }

    pub(super) fn prepare_whole_column_funded(
        &self,
        name: &str,
        values: Column,
        budget: &MemoryBudget,
    ) -> Result<(Column, usize)> {
        let view = self.visible_view();
        let start = view.phys_start().as_usize();
        let rows = view.height();
        if start == 0 {
            if (self.frame.width() > 0 || self.frame.height() > 0) && values.len() != rows {
                return Err(VolasError::Shape(format!(
                    "column {name:?} has length {} but frame height is {rows}",
                    values.len()
                )));
            }
            return Ok((values, 0));
        }
        if values.len() != rows {
            return Err(VolasError::Value(format!(
                "length of values ({}) does not match the window length ({rows})",
                values.len()
            )));
        }
        let _leases = {
            let mut owners = Vec::new();
            values.collect_owners(&mut owners)?;
            LeaseBag::admit_owners(owners, budget, "windowed column assignment")?
        };
        let dtype = values.dtype();
        let hidden_msg = || {
            format!(
                "cannot assign {dtype} values to column '{name}' of a windowed frame: its \
                 hidden lookback margin holds values {dtype} cannot hold exactly"
            )
        };
        let (col, protected_rows) = match self.frame.column(name) {
            Ok(old) => {
                let hidden = crate::exec::slice_operand(old, 0, start, budget)?;
                let mut kept = hidden
                    .convert_lossless_funded(dtype, budget)
                    .map_err(|error| match error {
                        VolasError::Memory(_) => error,
                        _ => error.with_message(hidden_msg()),
                    })?;
                let preserves_raw = if hidden.dtype().is_numeric() && kept.dtype().is_numeric() {
                    let same_prefix = (0..start).all(|i| {
                        hidden.is_valid(i) == kept.is_valid(i)
                            && (!hidden.is_valid(i)
                                || hidden.get_f64(i).to_bits() == kept.get_f64(i).to_bits())
                    });
                    if !same_prefix {
                        return Err(VolasError::PrecisionLoss(hidden_msg()));
                    }
                    !self.is_computed(name)
                } else {
                    !self.is_computed(name) && hidden.dtype() == kept.dtype()
                };
                kept.append_funded(&values, budget)?;
                (kept, if preserves_raw { start } else { 0 })
            }
            Err(_) => (values.prepend_missing_funded(start, budget)?, 0),
        };
        Ok((col, protected_rows))
    }
}

#[cfg(test)]
mod tests {
    use volas_core::{Column, DType, DataFrame, VolasError};
    use volas_compute::IndicatorOptions;

    use super::*;

    fn sample_live(rows: usize) -> LiveFrame {
        let close = Column::f64((1..=rows).map(|i| i as f64).collect());
        let df = DataFrame::new(vec!["close".into()], vec![close], None).unwrap();
        LiveFrame::new(df).unwrap()
    }

    fn bind_ast(frame: &LiveFrame, text: &str) -> Ast {
        let parsed = crate::parse(text).unwrap();
        crate::bind_frame(&parsed, &|name| frame.frame().has_column(name)).unwrap()
    }

    #[test]
    fn from_directives_derives_max_lookback_and_rejects_empty_or_zero_window() {
        let state = WindowState::from_directives(5, ["mom:4", "ma:10", "ema:3"]).unwrap();
        assert_eq!(state.window(), 5);
        assert_eq!(state.lookback(), 10);
        assert!(matches!(
            WindowState::from_directives(5, std::iter::empty::<&str>()),
            Err(BoundedError::EmptyDirectives)
        ));
        assert!(matches!(
            WindowState::from_directives(0, ["ma:3"]),
            Err(BoundedError::Core(VolasError::Value(_)))
        ));
    }

    #[test]
    fn check_bound_admission_enforces_history_classes() {
        let mut live = sample_live(12);
        live.set_window_in(WindowState::new(4, 5).unwrap(), &MemoryBudget::tracked())
            .unwrap();

        let within = bind_ast(&live, "mom:5");
        assert!(live.check_bound_admission(&within, "mom:5").is_ok());

        let past = bind_ast(&live, "mom:6");
        let rej = live.check_bound_admission(&past, "mom:6").unwrap_err();
        assert!(!rej.is_declared);
        assert_eq!(rej.window, 4);
        assert_eq!(rej.kind, BoundRejectionKind::WindowLookback { required: 6, kept: 5 });

        let acc = bind_ast(&live, "ma:4");
        let rej = live.check_bound_admission(&acc, "ma:4").unwrap_err();
        assert_eq!(rej.kind, BoundRejectionKind::Accumulating);
        assert_eq!(rej.kind.reason(), "it carries a running accumulator (a class-2 directive)");

        let counted = bind_ast(&live, "increase:3");
        let rej = live.check_bound_admission(&counted, "increase:3").unwrap_err();
        assert_eq!(rej.kind, BoundRejectionKind::Counted);
        assert_eq!(rej.kind.reason(), "it counts a run of rows (a class-3 directive)");

        let carried = bind_ast(&live, "ema:5");
        let rej = live.check_bound_admission(&carried, "ema:5").unwrap_err();
        assert_eq!(rej.kind, BoundRejectionKind::Recursive { capacity: 9 });
        assert_eq!(rej.kind.reason(), "each of its values depends on every row before it, and the frame keeps only its last 9 rows");
        let err = VolasError::from(rej);
        assert!(matches!(
            err,
            VolasError::Value(ref m)
                if !m.contains("DataFrame(") && !m.contains("df[") && !m.contains("max_lookback")
        ));
    }

    #[test]
    fn install_window_rejects_existing_cached_column_exceeding_margin() {
        let mut live = sample_live(10);
        let ast = bind_ast(&live, "ma:8");
        let mut budget = MemoryBudget::tracked();
        live.install_computed(
            "ma:8",
            ast,
            IndicatorOptions::default(),
            &mut budget,
        )
        .unwrap();

        let err = live
            .install_window(WindowState::new(3, 5).unwrap(), &budget)
            .unwrap_err();
        assert!(matches!(
            err,
            VolasError::Value(ref m)
                if m.contains("cannot keep 'ma:8' on a windowed frame with lookback=5")
                    && !m.contains("max_lookback")
        ));
        assert!(live.window().is_none());

        live.install_window(WindowState::new(3, 7).unwrap(), &budget)
            .unwrap();
        assert_eq!(live.window().unwrap().lookback(), 7);
    }

    #[test]
    fn prepare_whole_column_enforces_hidden_margin_narrowing_and_protection() {
        let df = DataFrame::new(
            vec!["exact".into(), "lossy".into(), "with_nan".into()],
            vec![
                Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0]),
                Column::f64(vec![0.1, 2.0, 3.0, 4.0, 5.0]),
                Column::f64(vec![f64::NAN, 1.5, 2.5, 3.5, 4.5]),
            ],
            None,
        )
        .unwrap();
        let live = LiveFrame::with_window(df, WindowState::new(2, 3).unwrap()).unwrap();

        let mut budget = MemoryBudget::tracked();
        let (col, protected) = live
            .prepare_whole_column("exact", Column::f32(vec![10.0, 20.0]), &mut budget)
            .unwrap();
        assert_eq!(col.dtype(), DType::F32);
        assert_eq!(col.len(), 5);
        assert_eq!(protected, 3);

        let err = live
            .prepare_whole_column("lossy", Column::f32(vec![10.0, 20.0]), &mut budget)
            .unwrap_err();
        assert!(matches!(
            err,
            VolasError::PrecisionLoss(ref m) if m.contains("cannot assign float32 values to column 'lossy'")
        ));

        let (nan_col, nan_protected) = live
            .prepare_whole_column("with_nan", Column::f32(vec![10.0, 20.0]), &mut budget)
            .unwrap();
        assert_eq!(nan_col.dtype(), DType::F32);
        assert_eq!(nan_protected, 3);

        let (new_col, new_protected) = live
            .prepare_whole_column("brand_new", Column::i64(vec![7, 8]), &mut budget)
            .unwrap();
        assert_eq!(new_col.len(), 5);
        assert_eq!(new_protected, 0);
        assert!(!new_col.is_valid(0));
        assert!(!new_col.is_valid(2));
        assert!(new_col.is_valid(3));

        let bad_len = live
            .prepare_whole_column("exact", Column::f64(vec![1.0, 2.0, 3.0]), &mut budget)
            .unwrap_err();
        assert!(matches!(
            bad_len,
            VolasError::Value(ref m) if m.contains("length of values (3) does not match the window length (2)")
        ));
    }
}
