//! Bounded rolling-window retention (`WindowState`), lookback declarations,
//! bounded-window directive admission, hidden-margin column preparation, and
//! absolute-origin admission.

use volas_compute::IndicatorOptions;
use volas_core::{Column, DataFrame, MemoryBudget, Result, VolasError};

use super::history::History;
use super::LiveFrame;
use crate::types::Ast;

/// A bounded frame's retention configuration.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowState {
    /// The output window M — the logical row count once warmed.
    window: usize,
    /// The hidden margin (`max_lookback`), shared by evaluation and continuation.
    lookback: usize,
    /// The rows retained after a drop: `window.max(2) + lookback`.
    capacity: usize,
    /// The physical row count that triggers a drop: twice the capacity.
    bound: usize,
    /// The columns the frame keeps by declaration (canonical names).
    declared: Vec<String>,
}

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
            declared: Vec::new(),
        })
    }

    pub fn check_positive(window: usize) -> Result<()> {
        if window == 0 {
            return Err(VolasError::Value("window must be a positive integer".into()));
        }
        Ok(())
    }

    /// Construct a restored retention with its `declared` columns.
    pub fn restored(window: usize, lookback: usize, declared: Vec<String>) -> Result<Self> {
        let mut state = Self::new(window, lookback)?;
        state.declared = declared;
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
        &self.declared
    }

    /// Mutable access to declared columns during construction.
    pub(crate) fn set_declared(&mut self, declared: Vec<String>) {
        self.declared = declared;
    }

    /// Record a canonical column name in the window's declared list if absent.
    pub(crate) fn add_declared(&mut self, name: String) {
        if !self.declared.contains(&name) {
            self.declared.push(name);
        }
    }

    /// Retain only declared columns that satisfy `keep`.
    pub(crate) fn retain_declared(&mut self, mut keep: impl FnMut(&str) -> bool) {
        self.declared.retain(|name| keep(name.as_str()));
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
    #[inline]
    pub fn window_and_margin(&self) -> usize {
        self.window + self.lookback
    }

    /// Visible `(start, len)` within a physical frame of `height` rows.
    #[inline]
    pub fn logical_range(&self, height: usize) -> (usize, usize) {
        let len = height.min(self.window);
        (height - len, len)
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
        for name in &self.declared {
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

#[cold]
#[inline(never)]
fn kept_margin_error(text: &str, kept: usize, required: usize) -> VolasError {
    VolasError::Value(format!(
        "cannot keep '{text}' on a windowed frame with lookback={kept}: it reads {required} \
         rows before each row. Declare it in the window lookback, or drop the column first."
    ))
}

#[cold]
#[inline(never)]
fn missing_directive_declaration() -> VolasError {
    VolasError::Value("non-default indicator options require a declared directive".into())
}

/// Lookback configuration for a bounded [`LiveFrame`]: either an explicit
/// hidden-margin row count or a non-empty list of directive strings whose
/// warm-up and resume reach determine the margin and which are materialized as
/// declared computed columns.
#[doc(hidden)]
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
#[doc(hidden)]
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
    #[doc(hidden)]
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

/// Structured cause of a [`BoundRejection`].
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoundRejectionKind {
    WindowLookback { required: usize, kept: usize },
    Accumulating,
    Counted,
    Recursive { capacity: usize },
}

/// Structured reason why a directive cannot be computed on-demand on a bounded [`LiveFrame`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundRejection {
    /// Original directive text as requested by the caller.
    pub text: String,
    /// Structured reason the directive exceeds the bounded frame's policy.
    pub kind: BoundRejectionKind,
    /// Canonical directive spelling.
    pub canonical: String,
    /// Whether the directive is already materialized as a computed column on the frame.
    pub is_declared: bool,
    /// The frame's logical output window length.
    pub window: usize,
}

impl BoundRejectionKind {
    /// The common domain reason, before an entry point adds its calling syntax.
    #[doc(hidden)]
    pub fn reason(&self) -> std::borrow::Cow<'static, str> {
        match *self {
            Self::WindowLookback { required, kept } => format!(
                "it reads {required} rows before each row, more than the {kept} rows kept"
            ).into(),
            Self::Accumulating => "it carries a running accumulator (a class-2 directive)".into(),
            Self::Counted => "it counts a run of rows (a class-3 directive)".into(),
            Self::Recursive { capacity } => format!(
                "each of its values depends on every row before it, and the frame keeps only its \
                 last {capacity} rows"
            ).into(),
        }
    }
}

impl From<BoundRejection> for VolasError {
    fn from(rejection: BoundRejection) -> Self {
        let reason = rejection.kind.reason();
        if rejection.is_declared {
            VolasError::Value(format!(
                "cannot compute '{}' from this windowed frame's rows: {reason}. It is declared — \
                 read its column '{}'.",
                rejection.text, rejection.canonical
            ))
        } else {
            VolasError::Value(format!(
                "cannot compute '{}' on this windowed frame: {reason}. Declare it when constructing \
                 the frame, or compute it on an unbounded frame.",
                rejection.text
            ))
        }
    }
}

/// Structured conflict when a declared directive's canonical column name collides with
/// a physical data column (either by exact name or shared directive identity).
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclarableConflict {
    pub text: String,
    pub canonical: String,
    pub data_column: String,
    pub kind: DeclarableConflictKind,
}

/// How the physical label collides with the declaration.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeclarableConflictKind {
    ExactName,
    SharedDirectiveIdentity,
}

impl From<DeclarableConflict> for VolasError {
    fn from(conflict: DeclarableConflict) -> Self {
        if conflict.kind == DeclarableConflictKind::ExactName {
            VolasError::Value(format!(
                "cannot declare '{}': its column name '{}' is a data column of this frame. \
                 Rename the data column or declare another directive.",
                conflict.text, conflict.canonical
            ))
        } else {
            VolasError::Value(format!(
                "cannot declare '{}': its column name '{}' shares directive identity with data \
                 column '{}' of this frame. Rename the data column or declare another directive.",
                conflict.text, conflict.canonical, conflict.data_column
            ))
        }
    }
}

/// Structured domain error returned by bounded-frame construction (`into_bounded` / `bounded_with`),
/// allowing language bindings to format binding-specific hints while keeping `volas-directive`
/// language-neutral.
#[doc(hidden)]
#[derive(Debug)]
pub enum BoundedError {
    EmptyDirectives,
    DeclarableConflict(DeclarableConflict),
    KeptMarginExceeded {
        text: String,
        kept: usize,
        required: usize,
    },
    MissingDirectiveDeclaration,
    Core(VolasError),
}

impl From<VolasError> for BoundedError {
    fn from(err: VolasError) -> Self {
        Self::Core(err)
    }
}

impl From<DeclarableConflict> for BoundedError {
    fn from(conflict: DeclarableConflict) -> Self {
        Self::DeclarableConflict(conflict)
    }
}

impl From<BoundedError> for VolasError {
    fn from(err: BoundedError) -> Self {
        match err {
            BoundedError::EmptyDirectives => VolasError::Value(
                "window lookback directives must not be empty".into(),
            ),
            BoundedError::DeclarableConflict(conflict) => conflict.into(),
            BoundedError::KeptMarginExceeded {
                text,
                kept,
                required,
            } => kept_margin_error(&text, kept, required),
            BoundedError::MissingDirectiveDeclaration => missing_directive_declaration(),
            BoundedError::Core(err) => err,
        }
    }
}

impl LiveFrame {
    /// Construct a bounded [`LiveFrame`] that keeps the last `window` logical rows
    /// plus the hidden lookback margin derived from `declared`. Commits the resulting
    /// frame's resident bytes to `budget`.
    ///
    /// A bounded frame exposes at most `window` logical rows via
    /// [`LiveFrame::logical_range`], while retaining an additional hidden margin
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
    /// - any directive in `declared` fails to parse or bind (`VolasError::Parse` /
    ///   `VolasError::Directive` / `VolasError::ColumnNotFound`),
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
    #[doc(hidden)]
    pub fn bounded_with(
        frame: DataFrame,
        options: BoundedOptions,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, BoundedError> {
        Self::new(frame)?.into_bounded(options, None, budget)
    }

    /// Apply pre-validated [`BoundedOptions`] to an existing [`LiveFrame`],
    /// installing the window, materializing declared directives, and running
    /// initial compaction if past the drop bound.
    #[doc(hidden)]
    pub fn into_bounded(
        mut self,
        BoundedOptions {
            state,
            declared,
            options,
            require_directive,
        }: BoundedOptions,
        reservation: Option<volas_core::materialization::MemoryReservation>,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, BoundedError> {
        self.adopt_reservation(reservation, budget)?;
        self.install_window_structured(state, budget)?;
        let mut nodes = Vec::with_capacity(declared.len());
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
            return Err(BoundedError::MissingDirectiveDeclaration);
        }
        for (canonical, node) in &nodes {
            if self.is_computed(canonical) {
                self.require_cached_options(canonical, options)?;
            } else {
                let prepared = budget.transient(|scope| {
                    crate::PreparedCache::prepare_declaration_in(&self, node, canonical, options, scope)
                })?;
                self.cache_prepared_in(prepared, budget)?;
            }
            self.declare_window_column(canonical.clone());
        }
        self.maybe_compact_in(budget)?;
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
        budget: &mut MemoryBudget,
    ) -> std::result::Result<(), BoundedError> {
        for name in self.frame.names() {
            if let Some(directive) = self.computed_directive(name) {
                state.check_kept_structured(directive, name)?;
            }
        }
        let (candidate, ()) = self.stage_mutation_in(budget, |frame, scope| {
            let staged = frame.stage_carried_checkpoints(scope)?;
            frame.commit_carried_checkpoints(staged)?;
            frame.set_window(state);
            Ok(())
        })?;
        self.commit_staged_candidate(candidate, None, budget)?;
        Ok(())
    }

    /// Install a bounded [`WindowState`], verify every already-cached computed column fits
    /// within its lookback margin, and seed checkpoints for carried states within `budget`.
    #[doc(hidden)]
    pub fn install_window(&mut self, state: WindowState, budget: &mut MemoryBudget) -> Result<()> {
        self.install_window_structured(state, budget)
            .map_err(VolasError::from)
    }

    /// Verify that `node` fits within this frame's bounded lookback margin (no-op when unbounded).
    #[doc(hidden)]
    pub fn check_kept(&self, node: &Ast, text: &str) -> Result<()> {
        match self.window.as_ref() {
            Some(w) => w.check_kept(node, text),
            None => Ok(()),
        }
    }

    /// Check whether a directive requested after construction can be computed on-demand
    /// on this frame, returning a structured [`BoundRejection`] if refused.
    #[doc(hidden)]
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

    /// Find an execution input that proves the first visible value. Try the
    /// physical frame first and materialize older retained rows only if needed.
    pub(crate) fn visible_execution_input(
        &self,
        node: &Ast,
        options: IndicatorOptions,
        budget: &mut volas_core::materialization::BudgetScope<'_>,
    ) -> Result<(Option<Self>, usize)> {
        if self.window.is_none() || self.height() == 0 {
            return Ok((None, 0));
        }
        let (visible, _) = self.logical_range();
        let start = self.visible_suffix_start(node, visible, options, budget)?;
        if start != 0 || self.origin == 0 {
            return Ok((None, start));
        }
        if let (Some(lead), crate::types::Node::Command(cmd)) = (&self.lead, node.node()) {
            let slots = cmd.args.spec.read_slots_range();
            if slots.len() == 1 && crate::lookback::history(node) == History::Window {
                let name = match crate::exec::operand(&cmd.series, slots.start) {
                    Some(crate::types::Node::Data(name)) => Some(name.as_str()),
                    None => Some(cmd.args.spec.series[slots.start]),
                    _ => None,
                };
                // A name added since the retained input schema was recorded
                // has no earlier observations in that history.
                if name.is_some_and(|name| !lead.recorded_name(name)) {
                    return Ok((None, 0));
                }
            }
        }
        let exact = |input: &Self, offset, budget: &mut MemoryBudget| {
            crate::exec_resume::window_context::window_context_is_exact(
                input.frame(), node, (input.origin(), visible + offset, 0),
                options, 0, budget,
            )
        };
        if exact(self, 0, budget)? {
            return Ok((None, 0));
        }
        if self.lead_rows() != 0 {
            let led = self.led_in(self, self.lead_rows(), budget)?;
            let offset = self.origin() - led.origin();
            let start = led.visible_suffix_start(node, visible + offset, options, budget)?;
            if start != 0 || led.origin() == 0 || exact(&led, offset, budget)? {
                return Ok((Some(led), start));
            }
        }
        Err(crate::exec_resume::window_context::missing_observation_history(&crate::stringify(node)))
    }

    /// Start a finite evaluation at the most recent complete physical warm-up.
    /// Gapped windows can still request older rows from the normal lead owner.
    pub(crate) fn visible_suffix_start(
        &self, node: &Ast, visible: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
    ) -> Result<usize> {
        let reach = crate::lookback::reach(node);
        if reach.history != crate::spec::History::Window {
            return Ok(0);
        }
        let start = visible.saturating_sub(reach.lookback);
        if start != 0 && crate::exec_resume::window_context::retained_prefix_is_exact(
            self.frame(), node, self.origin(), start..visible, 0, options, budget,
        )? {
            return Ok(start);
        }
        Ok(0)
    }

    /// Prepare a whole-column assignment over visible rows, returning the physical column
    /// and the number of leading hidden-margin rows whose raw history is preserved.
    ///
    /// An unbounded frame stores `values` as they are. A windowed frame writes its visible
    /// rows only: its hidden margin keeps the history it holds — an existing column's own
    /// values converted losslessly into `values.dtype()` (including exact numeric
    /// narrowing) — or, for a new column, missing values.
    #[doc(hidden)]
    pub fn prepare_whole_column_in(
        &self,
        name: &str,
        values: Column,
        budget: &mut MemoryBudget,
    ) -> Result<(Column, usize)> {
        let (start, rows) = self.logical_range();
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
        let mut input = budget.scope();
        self.admit_column_input(&values, &mut input)?;
        let budget = &mut *input;
        let dtype = values.dtype();
        let hidden_msg = || {
            format!(
                "cannot assign {dtype} values to column '{name}' of a windowed frame: its \
                 hidden lookback margin holds values {dtype} cannot hold exactly"
            )
        };
        let (mut col, protected_rows) = match self.frame.column(name) {
            Ok(old) => {
                let workspace = budget.workspace("visible column history");
                let hidden = crate::exec::slice_operand(old, 0, start, &workspace)?;
                let kept = hidden
                    .convert_lossless(dtype, budget)
                    .map_err(|error| match error {
                        VolasError::Memory(_) => error,
                        _ => error.with_message(hidden_msg()),
                    })?;
                let preserves_raw = if hidden.dtype().is_numeric() && kept.dtype().is_numeric() {
                    if !super::computed::same_indicator_f64_prefix(&hidden, &kept, start) {
                        return Err(VolasError::PrecisionLoss(hidden_msg()));
                    }
                    !self.is_computed(name)
                } else {
                    !self.is_computed(name) && hidden.dtype() == kept.dtype()
                };
                (kept, if preserves_raw { start } else { 0 })
            }
            Err(_) => {
                let total_rows = start.saturating_add(values.len());
                let total_bytes = volas_core::na_storage_bytes(dtype, start);
                budget.check_transient(total_rows, total_bytes, "window column values")?;
                (Column::na_of(dtype, start)?, 0)
            }
        };
        col.append_in_budget(&values, budget)?;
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
        live.set_window(WindowState::new(4, 5).unwrap());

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
        let mut budget = volas_core::MemoryBudget::host_default();
        live.install_computed(
            "ma:8",
            ast,
            IndicatorOptions::default(),
            &mut budget,
        )
        .unwrap();

        let err = live
            .install_window(WindowState::new(3, 5).unwrap(), &mut budget)
            .unwrap_err();
        assert!(matches!(
            err,
            VolasError::Value(ref m)
                if m.contains("cannot keep 'ma:8' on a windowed frame with lookback=5")
                    && !m.contains("max_lookback")
        ));
        assert!(live.window().is_none());

        live.install_window(WindowState::new(3, 7).unwrap(), &mut budget)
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

        let mut budget = MemoryBudget::host_default();
        let (col, protected) = live
            .prepare_whole_column_in("exact", Column::f32(vec![10.0, 20.0]), &mut budget)
            .unwrap();
        assert_eq!(col.dtype(), DType::F32);
        assert_eq!(col.len(), 5);
        assert_eq!(protected, 3);

        let err = live
            .prepare_whole_column_in("lossy", Column::f32(vec![10.0, 20.0]), &mut budget)
            .unwrap_err();
        assert!(matches!(
            err,
            VolasError::PrecisionLoss(ref m) if m.contains("cannot assign float32 values to column 'lossy'")
        ));

        let (nan_col, nan_protected) = live
            .prepare_whole_column_in("with_nan", Column::f32(vec![10.0, 20.0]), &mut budget)
            .unwrap();
        assert_eq!(nan_col.dtype(), DType::F32);
        assert_eq!(nan_protected, 3);

        let (new_col, new_protected) = live
            .prepare_whole_column_in("brand_new", Column::i64(vec![7, 8]), &mut budget)
            .unwrap();
        assert_eq!(new_col.len(), 5);
        assert_eq!(new_protected, 0);
        assert!(!new_col.is_valid(0));
        assert!(!new_col.is_valid(2));
        assert!(new_col.is_valid(3));

        let bad_len = live
            .prepare_whole_column_in("exact", Column::f64(vec![1.0, 2.0, 3.0]), &mut budget)
            .unwrap_err();
        assert!(matches!(
            bad_len,
            VolasError::Value(ref m) if m.contains("length of values (3) does not match the window length (2)")
        ));
    }
}
