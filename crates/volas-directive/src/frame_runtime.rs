//! The cached-directive refresh: recomputing the stale tail of materialized
//! directive columns after an append, a replaced last row, or a time-frame forming
//! bar — kept in its own module so the refresh policy lives apart from the frame's
//! construction / access surface.
//!
//! A cached column keeps the directive it computes, bound against the frame when it was
//! cached (`ComputedMeta::directive`): a refresh continues exactly that tree — never a
//! re-parse of the column's name — over the live frame, whose cached columns it never
//! reads (every bare name in the bound tree is a data column or an explicit command).
//!
//! Every frame (plain or time-frame) keeps, per recursive cached column, the state as
//! of its last valid row and the state as of the row before (`ComputedMeta`); every
//! successful resume leaves both. A one-row step advances one live session in place
//! (typed recurrence activity or mirrored rolling tails) that holds both in one
//! shared owner. The earlier row is its last-row record.
//! Every one-row step goes through the live frame's one entry
//! (`LiveFrame::advance_computed_in`, see [`advance_cached_in_budget`]). A new row
//! resumes from the first in one step; a replaced last row first drops back to the
//! second (`LiveFrame::invalidate_computed_forming_row`) and resumes from it — so a
//! refresh never re-steps or recomputes the rows before the stale ones.
//!
//! A refresh of one cached column is one transaction: a multi-row resume, a recovered
//! slice state and the anchors it passes are prepared aside and published together
//! with the values, so a failure at any row leaves the column, its cursor, its
//! continuation and its history exactly as they were. A recursion whose
//! history starts before the frame's row 0 (a bounded window dropped its head) is
//! recomputed only by replaying its checkpoint (`crate::live::Checkpoint`); without one
//! a recompute raises rather than restart the recursion on the rows the frame holds.
//!
//! ```compile_fail,E0432
//! use volas_directive::frame_runtime::advance_cached_in;
//! ```
//!
//! ```compile_fail,E0432
//! use volas_directive::exec::execute_resume_in;
//! ```
//!
//! ```compile_fail,E0432
//! use volas_directive::exec::measure_projection_reads;
//! ```

use std::sync::Arc;

use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Column, DataFrame, MemoryBudget, Result, Scalar, VolasError};
use volas_compute::IndicatorOptions;

use crate::exec_resume::history;
use crate::exec_resume::publication_endpoints;
use crate::exec_resume::state::ring::{self as scalar, StepOutcome};
use crate::exec_resume::window_context::window_context_is_exact;
use crate::live::{
    CachePublication, CacheStates, CarriedStates, Checkpoint, CheckpointBinding, History,
    LiveFrame, Reach, StateBuffer,
};
use crate::operands::Frame;
use crate::types::Ast;

mod install;

#[cfg(test)]
std::thread_local! {
    // Input rows the refresh paths evaluate, for the work-bound tests.
    static REFRESH_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    // Staged prefixes the observation of a failing cold column refreshes, for the same tests.
    static STAGED_PREFIXES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Record that a refresh path evaluates `rows` input rows (counted in tests only).
#[inline(always)]
fn work(_rows: usize) {
    #[cfg(test)]
    REFRESH_ROWS.with(|count| count.set(count.get() + _rows));
}

/// A stale cached column's cursor as the refresh decides on it: its reach, valid rows,
/// where its history starts and whether its processed history is past the warm-up.
#[derive(Clone, Copy)]
struct Stale {
    reach: Reach,
    vr: usize,
    since: usize,
    warm: bool,
    state_ready: bool,
    rebind_window: bool,
}

impl Stale {
    fn of<Name>(stale: &crate::live::StaleComputed<Name>) -> Self {
        Self {
            reach: stale.reach, vr: stale.valid_rows, since: stale.since,
            warm: stale.warm, state_ready: stale.state_ready, rebind_window: false,
        }
    }
}

/// A computed result ready to install under its bound identity.
pub struct PreparedCache {
    name: String,
    directive: Ast,
    reach: Reach,
    values: Column,
    states: [Option<StateBuffer>; 2],
    anchors: Vec<Checkpoint>,
    options: IndicatorOptions,
    origin: usize,
    binding_key: Arc<str>,
    source_binding: Option<CheckpointBinding>,
}

/// Row bounds of the frame's retained window, when it has one.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub(crate) struct CacheWindow {
    pub retained_start: usize,
    pub visible_start: usize,
    pub capacity: usize,
}

/// Advance cached column `name` of `frame` by its next row, `position` (the row and
/// where its history starts, in `led`'s rows when given: the frame preceded by rows
/// of its lead). The live frame lends the column's continuation for this one call
/// (`LiveFrame::advance_computed_in`): a recurrence advances its live session (a
/// warm-up included), other scalar continuations their rolling tails, and the
/// row is published with it. `None` when the column has no row to advance or the
/// step declines.
#[doc(hidden)]
pub fn advance_cached_in_budget(
    frame: &mut LiveFrame, name: &str, node: &Ast, position: (usize, usize), led: Option<&LiveFrame>,
    budget: &mut MemoryBudget,
) -> Result<Option<Scalar>> {
    let workspace = budget.workspace("cache row advance");
    advance_cached_in(frame, name, node, position, led, &workspace)
}

pub(crate) fn advance_cached_in(
    frame: &mut LiveFrame, name: &str, node: &Ast, position: (usize, usize), led: Option<&LiveFrame>,
    workspace: &AdmittedWorkspace,
) -> Result<Option<Scalar>> {
    advance_cached_with(frame, name, node, position, led, workspace).map(|(value, _)| value)
}

fn advance_cached_with(
    frame: &mut LiveFrame, name: &str, node: &Ast, position: (usize, usize), led: Option<&LiveFrame>,
    workspace: &AdmittedWorkspace,
) -> Result<(Option<Scalar>, StepOutcome)> {
    let bound = frame.computed_directive(name)
        .filter(|bound| *bound == node);
    if bound.is_none() { return Ok((None, StepOutcome::NotApplicable)); }
    let Some(options) = frame.computed_options(name) else { return Ok((None, StepOutcome::NotApplicable)); };
    let input = led.unwrap_or(frame);
    let Some(next) = input.origin().checked_add(position.0) else { return Ok((None, StepOutcome::NotApplicable)); };
    let Some(binding) = endpoint_at(frame, name, next, position.1, options)
    else { return Ok((None, StepOutcome::NotApplicable)); };
    if let Some(led) = led {
        let end = next.checked_add(1).ok_or_else(position_error)?;
        let entering = frame.checkpoint_binding(binding.key.clone(), options, position.1, end)?;
        if !led.proves_checkpoint(binding) || !led.proves_checkpoint(&entering) { return Ok((None, StepOutcome::NotApplicable)); }
    }
    if crate::exec_resume::uses_covered_prefix(node) {
        let (row, since) = position;
        if row.checked_add(1) != Some(input.height()) {
            return Ok((None, StepOutcome::NotApplicable));
        }
        let Some(prior) = frame.computed_resume_buffer(name) else { return Ok((None, StepOutcome::NotApplicable)); };
        let binding = history::source_binding(Frame::live(input, workspace).with_proof(frame).with_options(options), node, since, row + 1)?;
        let resident = prior.allocated_bytes() + frame.computed_resume_resident(name) + led.map_or(0, lead_bytes);
        let span = ResumeSpan { rows: row..row + 1, since, mark: None, resident, replay_only: false };
        let mut budget = workspace.sub_budget(1, 0)?;
        let Some(prepared) = prepare_resume(input, node, prior, span, options, &mut budget)? else {
            return Ok((None, StepOutcome::NotApplicable));
        };
        let value = prepared.output.numeric_scalar_at(0)?;
        let Some(from) = next.checked_sub(frame.origin()) else { return Ok((None, StepOutcome::NotApplicable)); };
        frame.publish_computed_in(name, CachePublication::Rows {
            from, tail: &prepared.output, continues: true,
            states: CacheStates::Endpoints(publication_endpoints(prepared.states, frame.height())),
            anchors: Vec::new(), pending: None, source_binding: Some(binding),
        }, &mut budget)?;
        return Ok((Some(value), StepOutcome::Stepped));
    }
    let mut outcome = StepOutcome::NotApplicable;
    let advance = |frame: &LiveFrame, session: &mut crate::live::CacheSession<'_>| {
        work(1);
        outcome = scalar::advance(session, led.unwrap_or(frame), node, position, options)?;
        Ok(())
    };
    let value = frame.advance_computed_in(name, workspace, advance)?;
    debug_assert_eq!(value.is_some(), matches!(outcome, StepOutcome::Stepped));
    Ok((value, outcome))
}

fn endpoint_at<'a>(
    frame: &'a LiveFrame, name: &str, next: usize, since: usize, options: IndicatorOptions,
) -> Option<&'a CheckpointBinding> {
    frame.computed_state_binding(name, false).filter(|binding| {
        binding.options == options && binding.history_start == since && binding.covered.end == next
    })
}

/// Refresh each requested stale column. Report whether any column was published,
/// including when a later column returns an error.
pub(crate) fn refresh_cached(
    frame: &mut LiveFrame, only: Option<&str>, window: Option<CacheWindow>, budget: &mut MemoryBudget,
) -> (bool, Result<()>) {
    let mut runtime = CacheRefresh { inner: frame, window, observe: false, budget };
    let mut published = false;
    let result = runtime.refresh(only, &mut published);
    (published, result)
}

/// Refresh each stale cached column whose first output is not known yet, so the
/// frame records its warm-up position before a bounded window can drop the rows it
/// read. A column that has one stays lazy. An error stays deferred to the column's
/// next read; the valid prefix before the failing row is still published, so it is
/// never lost. Report whether any column was published.
pub(crate) fn observe_cold(
    frame: &mut LiveFrame, window: Option<CacheWindow>, budget: &mut MemoryBudget,
) -> bool {
    let mut published = false;
    for name in frame.cold_stale_computed_names() {
        let mut runtime = CacheRefresh { inner: frame, window, observe: true, budget };
        // The error is the column's own and is raised again by its next read.
        let _ = runtime.refresh(Some(&name), &mut published);
    }
    published
}

pub(super) fn error_allows_retained_restart(error: &VolasError) -> bool {
    matches!(error, VolasError::Overflow(_) | VolasError::PrecisionLoss(_))
}

fn can_restart_retained(
    reach: Reach,
    origin: usize,
    since: usize,
    vr: usize,
    retained: usize,
) -> bool {
    matches!(reach.history, History::Window | History::Accumulating)
        && since < origin.saturating_add(retained)
        && vr < retained.saturating_add(reach.lead())
}

/// Single owner for retained-window restart eligibility and exactness:
/// checks structural restart bounds (`can_restart_retained`) and proves
/// `window_context_is_exact` over `[retained, height)` from `vr.max(visible_start)`
/// onward so NA gaps in the retained margin cannot silently swallow errors or
/// produce wrong `NA` values.
#[expect(
    clippy::too_many_arguments,
    reason = "retained-window exactness check carries cursor, bounds, resident bytes, options, and caller budget"
)]
pub(super) fn retained_window_is_exact(
    input: &LiveFrame,
    node: &Ast,
    reach: Reach,
    (vr, since): (usize, usize),
    (retained, visible_start): (usize, usize),
    resident: u128,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
) -> Result<bool> {
    if !can_restart_retained(reach, input.origin(), since, vr, retained) {
        return Ok(false);
    }
    let df = input.frame();
    let height = df.height();
    if retained >= height {
        return Ok(false);
    }
    let target = vr.max(visible_start).saturating_sub(retained);
    if retained == 0 {
        return window_context_is_exact(df, node, target, options, resident, budget);
    }
    let ws = budget.workspace("frame slice bytes");
    let (slice_df, bytes) = df.slice_data_for_execution(retained, height, &ws, resident)?;
    window_context_is_exact(
        &slice_df,
        node,
        target,
        options,
        bytes.saturating_add(resident),
        budget,
    )
}

/// Single owner for whether a cached column needs observation-clock history
/// retention before a head-dropping compaction or slice cut, and how many prior
/// observations on its clock it requires (`None` = no observation-clock
/// retention needed; `Some(n)` = keep enough rows to hold `n` observations on
/// the column's clock before the cut, or seal a retention checkpoint).
pub(crate) fn retention_observations_needed(
    meta: &crate::live::ComputedMeta,
    frame: &DataFrame,
) -> Option<usize> {
    install::retention_observations_needed_impl(meta, frame)
}

/// Execute a finite window over the retained rows `[start, height)` and align the
/// output to `vr`, keeping endpoints only when the retained slice starts at `since`.
#[cold]
#[inline(never)]
#[expect(clippy::too_many_arguments, reason = "retained-window restart carries slice bounds, history start, resident bytes, options, and caller budget")]
pub(super) fn compute_retained_window_in(
    input: &LiveFrame,
    node: &Ast,
    vr: usize,
    start: usize,
    since: usize,
    resident: u128,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
) -> Result<(Column, [Option<StateBuffer>; 2])> {
    let df = input.frame();
    let height = df.height();
    let mut scope = budget.scope();
    let retained = (start > 0)
        .then(|| {
            let ws = scope.workspace("frame slice bytes");
            df.slice_data_for_execution(start, height, &ws, resident)
        })
        .transpose()?;
    let (slice_df, input_origin, bytes) = retained.as_ref().map_or(
        (df, input.origin(), 0),
        |(slice_df, bytes)| (slice_df, input.origin() + start, *bytes),
    );
    work(slice_df.height());
    let ws = scope.workspace("retained window cache");
    let (mut values, state, before, _) = crate::exec_resume::execute_for_live_cache_in(
        Frame::new(slice_df, &ws)
            .with_origin(input_origin)
            .with_proof(input)
            .with_options(options),
        node,
        resident.saturating_add(bytes),
        &mut scope,
    )?;
    let exact = input_origin == since;
    drop(retained);
    let endpoints = if exact {
        publication_endpoints([state, before], height)
    } else {
        drop((state, before));
        [None, None]
    };
    if vr < start {
        let ep_bytes: u128 = endpoints
            .iter()
            .flatten()
            .map(StateBuffer::allocated_bytes)
            .sum();
        values = values.prepend_missing_in_budget(
            start - vr,
            resident.saturating_add(ep_bytes),
            &mut scope,
        )?;
        let out_bytes = values.storage_bytes();
        scope.commit_net(values.len(), out_bytes, "retained cache column")?;
    } else {
        values = values.slice(vr - start, values.len())?;
        scope.commit();
    }
    Ok((values, endpoints))
}

struct CacheRefresh<'a> {
    inner: &'a mut LiveFrame,
    window: Option<CacheWindow>,
    /// Publish the valid prefix of a cold column whose refresh fails.
    observe: bool,
    budget: &'a mut MemoryBudget,
}

impl CacheRefresh<'_> {
    fn refresh(&mut self, only: Option<&str>, published: &mut bool) -> Result<()> {
        let height = self.inner.height();
        for stale in self.inner.shared_stale_computed_columns(only) {
            let node = &stale.directive;
            let Some(options) = self.inner.computed_options(&stale.name) else {
                return Err(VolasError::Value("computed directive has no options".into()));
            };
            let cold = stale.first_present.is_none();
            // A column without a first output yet reads its whole stale range: a
            // restart at the retained rows would skip the output that ends its warm-up.
            let upper = self
                .inner
                .retained_bytes()
                .saturating_add(install::column_refresh_upper(self.inner, &stale.name, node, height));
            let window = self.window;
            let observe = self.observe;
            let name = &stale.name;
            let stale_cursor = Stale::of(&stale);
            let mut col_published = false;
            let result = self.inner.with_atomic_reservation(
                self.budget,
                upper,
                "live frame",
                |inner, budget| {
                    let mut scope = budget.scope();
                    let mut step = CacheRefresh { inner, window, observe, budget: &mut scope };
                    let res = match step.refresh_column(name, node, stale_cursor, height, cold, options) {
                        Ok(()) => {
                            col_published = true;
                            Ok(())
                        }
                        Err(error @ VolasError::Memory(_)) => Err(error),
                        Err(error) if cold => {
                            step.refresh_cold(name, node, height, error, &mut col_published, options)
                        }
                        Err(error) => Err(error),
                    };
                    drop(scope);
                    if observe && col_published { Ok(()) } else { res }
                },
            );
            if col_published {
                *published = true;
            }
            result?;
        }
        Ok(())
    }

    /// A cold column's refresh failed at some row. Its outputs before that row depend
    /// only on rows before it: when observing, publish that prefix. Then restart a
    /// finite window at the retained rows, which a failing input no longer reaches.
    #[cold]
    #[inline(never)]
    fn refresh_cold(
        &mut self, name: &std::sync::Arc<str>, node: &Ast, height: usize, error: VolasError, published: &mut bool, options: IndicatorOptions,
    ) -> Result<()> {
        if self.observe
            && options.nan_policy != volas_core::NanPolicy::Raise
            && self.publish_valid_prefix(name, height)?
        {
            *published = true;
        }
        let stale = self.inner.shared_stale_computed_columns(Some(name)).next().expect("a failed column stays stale");
        let stale = Stale::of(&stale);
        if !error_allows_retained_restart(&error)
            || !self.retained_window_is_exact(name, node, stale, options)?
        {
            return Err(error);
        }
        self.refresh_column(name, node, stale, height, false, options)?;
        *published = true;
        Ok(())
    }

    /// Publish the longest prefix of the stale range that refreshes, found by
    /// refreshing staged prefixes of the frame: probes of 1, 2, 4, … rows from the
    /// cursor, then a bisection of the last span. A column failing at its cursor costs
    /// one probe of one row, however many rows the frame holds. Report whether one was
    /// published.
    fn publish_valid_prefix(&mut self, name: &str, height: usize) -> Result<bool> {
        let vr = self.inner.shared_stale_computed_columns(Some(name)).next().expect("a failed column stays stale").valid_rows;
        // `done` refreshes (or is the cursor), `failed` does not: the whole range failed.
        let (mut done, mut failed, mut best) = (vr, height, None);
        let mut step = 1;
        let mut probing = true;
        while failed - done > 1 {
            let end = if probing { (done + step).min(failed - 1) } else { done + (failed - done) / 2 };
            match self.refresh_prefix(name, end)? {
                Some(staged) => {
                    (done, best) = (end, Some(staged));
                    step = step.saturating_mul(2);
                }
                None => {
                    failed = end;
                    probing = false;
                }
            }
        }
        let Some(staged) = best else { return Ok(false) };
        if staged.computed_binding_key(name) != self.inner.computed_binding_key(name) {
            return Ok(false);
        }
        let (tail, states) = staged.computed_tail(name, vr)?;
        let states = publication_endpoints(states, done);
        let node = staged.computed_directive(name)
            .ok_or_else(position_error)?;
        let since = staged.computed_since(name).ok_or_else(position_error)?;
        let options = staged.computed_options(name).ok_or_else(position_error)?;
        let ws = self.budget.workspace("valid prefix publication");
        let source_binding = publication_binding(
            Frame::live(&staged, &ws).with_proof(self.inner).with_options(options), node, since, done, vr,
        )?;
        self.inner.publish_computed_in(name, CachePublication::Rows {
            from: vr, tail: &tail, continues: false, states: CacheStates::Endpoints(states), anchors: Vec::new(), pending: None, source_binding,
        }, self.budget)?;
        Ok(true)
    }

    /// Rows `[0, end)` staged and refreshed exactly, or `None` when that refresh fails.
    fn refresh_prefix(&mut self, name: &str, end: usize) -> Result<Option<LiveFrame>> {
        #[cfg(test)]
        STAGED_PREFIXES.with(|count| count.set(count.get() + 1));
        let mut staged = self.inner.stage_prefix_in(name, end, self.budget)?;
        let mut runtime = CacheRefresh { inner: &mut staged, window: self.window, observe: false, budget: self.budget };
        let stale = runtime.inner.shared_stale_computed_columns(Some(name)).next().expect("a staged prefix is stale");
        let node = &stale.directive;
        let options = runtime.inner.computed_options(name).ok_or_else(position_error)?;
        match runtime.refresh_column(name, node, Stale::of(&stale), end, true, options) {
            Ok(()) => Ok(Some(staged)),
            Err(error @ VolasError::Memory(_)) => Err(error),
            Err(_) => Ok(None),
        }
    }

    /// Delegate retained-window restart checks to the single owner
    /// [`retained_window_is_exact`].
    fn retained_window_is_exact(
        &mut self,
        name: &str,
        node: &Ast,
        Stale { reach, vr, since, .. }: Stale,
        options: IndicatorOptions,
    ) -> Result<bool> {
        let Some(window) = self.window else {
            return Ok(false);
        };
        let resident = self.inner.computed_state_bytes(name);
        retained_window_is_exact(
            self.inner,
            node,
            reach,
            (vr, since),
            (window.retained_start, window.visible_start),
            resident,
            options,
            self.budget,
        )
    }

    /// Refresh one cached column whose rows `[vr, height)` are stale, continuing its
    /// bound directive `node` over the live frame. Unless `exact`, a finite window whose
    /// cursor lags the retained rows restarts there.
    fn refresh_column(
        &mut self,
        name: &str,
        node: &Ast,
        mut stale: Stale,
        height: usize,
        exact: bool,
        options: IndicatorOptions,
    ) -> Result<()> {
        let Stale { reach, vr, since, warm, state_ready: mut has_state, .. } = stale;
        let origin = self.inner.origin();
        let schema_changed = (self.inner.is_stale_by_write() || height - vr > 1)
            && self.inner.computed_binding_key(name) != Some(history::key_for(self.inner, node)?.as_ref());
        if !reach.history.recursive() && schema_changed {
            // The protected prefix survived the schema change. Recompute the stale
            // suffix from exact raw context before publishing any new endpoints.
            stale.rebind_window = true;
            return self.recompute_stale(name, node, stale, height, options);
        }
        if reach.history.recursive() && schema_changed {
            if since < origin {
                if self.inner.computed_checkpoint(name).is_some() {
                    let pending = self.pending_boundary(reach, 0);
                    return replay_column_in(
                        self.inner,
                        self.window,
                        name,
                        node,
                        (vr, height, since),
                        pending,
                        options,
                        self.budget,
                    );
                }
            } else {
                return self.recompute_stale(name, node, stale, height, options);
            }
        }
        // A protected prefix can leave a valid endpoint under the old schema.
        // Rebind its hidden raw boundary before attempting to lend that endpoint.
        if since < origin && self.inner.is_stale_by_write()
            && self.inner.computed_checkpoint(name).is_some_and(|point| history::raw_boundary_schema_changed(self.inner, point))
        {
            let pending = self.pending_boundary(reach, 0);
            return replay_column_in(self.inner, self.window, name, node, (vr, height, since), pending, options, self.budget);
        }
        if !exact && self.retained_window_is_exact(name, node, stale, options)? {
            let window = self.window.expect("a retained restart has a window");
            return self.refresh_retained_window(name, node, vr, window.retained_start, height, options);
        }
        let carried = crate::exec::uses_resume_cache(node, options)
            || matches!(node.continuation(), crate::types::Continuation::Chain(_));
        let can_resume = (warm || carried) && vr >= node.resume_inputs();
        let carries = crate::exec_resume::recurrence::directive_carries_continuation(node);
        let recovered = if can_resume
            && !has_state
            && vr > 0
            && carries
            && (reach.history.recursive() || self.window.is_none())
        {
            crate::replay::stage_states_at_in(self.inner, name, vr, self.budget)?
        } else {
            None
        };
        has_state |= recovered.is_some();
        let lead = self.inner.lead_rows();
        let led = if since < origin && lead > 0 {
            let needed = if has_state && reach.history.recursive() { reach.resume } else { reach.lead() };
            let rows = if crate::exec_resume::uses_covered_prefix(node) {
                lead.min(origin - since)
            } else if !has_state && since + lead >= origin {
                origin - since
            } else {
                needed.saturating_sub(vr).min(origin - since)
            };
            (rows > 0).then(|| self.inner.led_in(self.inner, rows, self.budget)).transpose()?
        } else {
            None
        };
        let offset = led.as_ref().map_or(0, |df| df.height() - height);
        let pending = if led.is_none() { self.pending_row(name, reach, vr) } else { None };
        if vr >= height {
            return Ok(());
        }
        let resume_eligible = (warm || carried) && vr + offset >= node.resume_inputs();
        if has_state && resume_eligible
            && self.try_resume_tail(
                name, node, (vr, height, since), offset, led.as_ref(), recovered, pending, options,
            )?
        {
            return Ok(());
        }
        if since < origin && led.is_none() && reach.history.recursive() && self.inner.computed_checkpoint(name).is_some() {
            let pending = self.pending_row(name, reach, 0);
            return replay_column_in(
                self.inner, self.window, name, node, (vr, height, since), pending, options, self.budget,
            );
        }
        if let Some(led) = led {
            return self.refresh_led(name, node, led, stale, height, options);
        }
        self.recompute_stale(name, node, stale, height, options)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "tail resume carries precomputed lead, recovered state, and pending checkpoint"
    )]
    fn try_resume_tail(
        &mut self,
        name: &str,
        node: &Ast,
        (from_row, height, since): (usize, usize, usize),
        offset: usize,
        led: Option<&LiveFrame>,
        recovered: Option<(CarriedStates, Vec<Checkpoint>)>,
        pending: Option<usize>,
        options: IndicatorOptions,
    ) -> Result<bool> {
        // One resident row can publish directly through the core scalar write.
        // A recovered slice or a pending checkpoint needs staged publication.
        let step = if recovered.is_none() && height - from_row == 1 && pending.is_none()
            && !crate::exec_resume::uses_covered_prefix(node)
        {
            let ws = self.budget.workspace("cache row advance");
            advance_cached_with(self.inner, name, node, (from_row + offset, since), led, &ws)?.1
        } else {
            StepOutcome::NotApplicable
        };
        let replay_only = match step {
            StepOutcome::Stepped => return Ok(true),
            StepOutcome::Declined => true,
            StepOutcome::NotApplicable => false,
        };
        let input = led.unwrap_or(self.inner);
        let replayed = recovered.is_some();
        let (prior, anchors) = match recovered {
            Some((CarriedStates { last: Some(words), .. }, anchors)) => {
                (Some(StateBuffer::try_from_in(&words, self.budget)?), anchors)
            }
            Some((_, anchors)) => (None, anchors),
            None => (self.inner.computed_resume_buffer(name).cloned(), Vec::new()),
        };
        let origin = self.inner.origin();
        let next = origin.checked_add(from_row).ok_or_else(position_error)?;
        let proven = endpoint_at(self.inner, name, next, since, options).is_some();
        let Some(prior) = prior.filter(|_| proven || replayed) else {
            return Ok(false);
        };
        let rows = from_row + offset..height + offset;
        let ws = self.budget.workspace("tail resume");
        let source_binding = publication_binding(
            Frame::live(input, &ws).with_proof(self.inner).with_options(options), node, since, rows.end, rows.start,
        )?;
        let resident = StateBuffer::resident_bytes([Some(&prior), self.inner.computed_resume_buffer(name)])
            + self.inner.computed_resume_resident(name) + led.map_or(0, lead_bytes);
        let mark = pending.map(|row| row + 1 - input.origin());
        let span = ResumeSpan { rows, since, mark, resident, replay_only };
        let Some(prepared) = prepare_resume(
            input, node, &prior, span, options, self.budget,
        )? else {
            return Ok(false);
        };
        let states = publication_endpoints(prepared.states, height);
        self.inner.publish_computed_in(name, CachePublication::Rows {
            from: from_row, tail: &prepared.output, continues: from_row == 0 && since < origin,
            states: CacheStates::Endpoints(states), anchors, pending: prepared.pending, source_binding,
        }, self.budget)?;
        Ok(true)
    }

    fn refresh_retained_window(&mut self, name: &str, node: &Ast, vr: usize, start: usize, height: usize, options: IndicatorOptions) -> Result<()> {
        let resident = self.inner.computed_state_bytes(name);
        let since = self.inner.computed_since(name).ok_or_else(position_error)?;
        let ws = self.budget.workspace("retained window");
        let source_binding = publication_binding(Frame::live(self.inner, &ws).with_options(options), node, since, height, vr)?;
        let (values, endpoints) = compute_retained_window_in(
            self.inner, node, vr, start, since, resident, options, self.budget,
        )?;
        // The column's history and its first output stay: a restart at the retained
        // rows only leaves the rows before them without values.
        self.inner.publish_computed_in(name, CachePublication::Rows {
            from: vr, tail: &values, continues: true, states: CacheStates::Endpoints(endpoints), anchors: Vec::new(), pending: None, source_binding,
        }, self.budget)
    }

    // The vector recompute owns its large temporary frame and state buffers.
    // Keeping that fallback out of refresh leaves scalar appends no stack slot
    // or register spills for buffers that only a declined resume can use.
    #[cold]
    #[inline(never)]
    fn recompute_stale(
        &mut self,
        name: &str,
        node: &Ast,
        stale: Stale,
        height: usize,
        options: IndicatorOptions,
    ) -> Result<()> {
        let Stale { reach, vr, since, warm, rebind_window, .. } = stale;
        let df = &*self.inner;
        let held = since >= df.origin();
        let lb = reach.lookback;
        // Try a short execution slice first. Its physical span is only a planning
        // hint: a gapped observation window can need more rows.
        let win = crate::lookback::warm_span(lb);
        if vr > win && crate::lookback::evaluates_on_a_window(node) {
            let resident = df.computed_state_bytes(name);
            let ws = self.budget.workspace("frame slice bytes");
            let (window, bytes) = df.frame().slice_data_for_execution(vr - win, height, &ws, resident)?;
            if window_context_is_exact(&window, node, win, options, bytes.saturating_add(resident), self.budget)? {
                return self.publish_window(name, node, Some((&window, df.origin() + (vr - win))), (stale, win), options, bytes);
            }
        }
        if !held {
            if !reach.history.recursive() {
                if window_context_is_exact(df.frame(), node, vr, options, df.computed_state_bytes(name), self.budget)? {
                    return self.publish_window(name, node, None, (stale, vr), options, 0);
                }
                let rows = df.lead_rows().min(df.origin() - since);
                if rows > 0 {
                    let led = df.led_in(df, rows, self.budget)?;
                    return self.refresh_led(name, node, led, stale, height, options);
                }
            }
            if rebind_window && df.computed_checkpoint(name).is_none() {
                return Err(window_history_lost(df, name));
            }
            // The rows the recursion started on are gone: replay its checkpoint.
            // Replay may pass rows before the stale tail.
            let pending = self.pending_row(name, reach, 0);
            return replay_column_in(self.inner, self.window, name, node, (vr, height, since), pending, options, self.budget);
        }
        // Cold / warm-up / no resume: recompute the column and capture both states.
        // Inside warm-up (`vr < lb`) the whole column is rewritten, re-applying the
        // full-series warm-up mask to the early rows, so they are frozen correctly when
        // the resume takes over at the warm boundary; past it only the stale tail is
        // (the rows before are exact — and a head-dropped slice's carried head is not
        // reproducible from its own rows).
        let schema_changed =
            df.computed_binding_key(name) != Some(history::key_for(df, node)?.as_ref());
        let from = if (warm || rebind_window) && !schema_changed { vr } else { 0 };
        let publication_since = if from == 0 { df.origin() } else { since };
        let ws = self.budget.workspace("cache recompute");
        let frame = Frame::live(df, &ws).with_options(options);
        let source_binding = publication_binding(frame, node, publication_since, height, from)?;
        work(df.height());
        let (recomputed, state, before, anchors) =
            crate::exec_resume::execute_for_live_cache_in(
                frame, node, df.computed_state_bytes(name),
                self.budget,
            )?;
        let tail = recomputed.slice(from, recomputed.len())?;
        let (states, anchors) = if publication_since == df.origin() { ([state, before], anchors) } else { ([None, None], Vec::new()) };
        self.publish_recomputed(name, node, (from, &tail, false), CacheStates::Endpoints(states), anchors, source_binding)
    }

    /// Refresh one cached column whose rows `[vr, height)` are stale over `led` — the
    /// live frame preceded by rows of its lead, which a resume or a
    /// recompute of row `vr` reads: a carried state resumes over it (reading the rows it
    /// needs before); otherwise a column that depends on a trailing window, or whose history
    /// the lead holds from its start, is recomputed over it — its rows' values are those of
    /// the whole history — and any other recursion replays its checkpoint (or raises).
    #[inline(never)]
    fn refresh_led(
        &mut self,
        name: &str,
        node: &Ast,
        led: LiveFrame,
        stale: Stale,
        height: usize,
        options: IndicatorOptions,
    ) -> Result<()> {
        let Stale { reach, vr, since, warm, rebind_window, .. } = stale;
        let off = led.height() - height;
        let bytes = lead_bytes(&led);
        let resident = bytes.saturating_add(self.inner.computed_state_bytes(name));
        if since < led.origin() {
            if !reach.history.recursive() {
                if window_context_is_exact(led.frame(), node, vr + off, options, resident, self.budget)? {
                    return self.publish_window(name, node, Some((led.frame(), led.origin())), (stale, vr + off), options, bytes);
                }
                let base = &*self.inner;
                let rows = base.lead_rows().min(base.origin() - since);
                if rows > off {
                    drop(led);
                    let extended = base.led_in(base, rows, self.budget)?;
                    return self.refresh_led(name, node, extended, stale, height, options);
                }
            }
            if rebind_window && self.inner.computed_checkpoint(name).is_none() {
                return Err(window_history_lost(self.inner, name));
            }
            drop(led);
            return replay_column_in(self.inner, self.window, name, node, (vr, height, since), None, options, self.budget);
        }
        if rebind_window {
            return self.publish_window(name, node, Some((led.frame(), led.origin())), (stale, vr + off), options, bytes);
        }
        let schema_changed = self.inner.computed_binding_key(name)
            != Some(history::key_for(self.inner, node)?.as_ref());
        let from = if warm && !schema_changed { vr } else { 0 };
        let ws = self.budget.workspace("led cache recompute");
        let frame = Frame::live(&led, &ws).with_proof(self.inner).with_options(options);
        let source_binding = publication_binding(
            frame, node, since, height + off, from + off,
        )?;
        work(led.height());
        let (recomputed, state, before, anchors) =
            crate::exec_resume::execute_for_live_cache_in(
                frame, node, resident,
                self.budget,
            )?;
        let tail = recomputed.slice(off + from, recomputed.len())?;
        let anchors = if since == led.origin() { anchors } else { Vec::new() };
        let states = publication_endpoints([state, before], height);
        self.publish_recomputed(name, node, (from, &tail, true), CacheStates::Endpoints(states), anchors, source_binding)
    }

    fn publish_window(
        &mut self, name: &str, node: &Ast, input: Option<(&DataFrame, usize)>,
        (stale, input_from): (Stale, usize), options: IndicatorOptions, bytes: u128,
    ) -> Result<()> {
        let Stale { vr: from, since, rebind_window, .. } = stale;
        let (input, input_origin) = input.unwrap_or((self.inner.frame(), self.inner.origin()));
        let restarts = from == 0 && input_from == 0;
        let since = if restarts { input_origin } else { since };
        let ws = self.budget.workspace("window recompute");
        let frame = Frame::new(input, &ws).with_origin(input_origin).with_proof(self.inner).with_options(options);
        let source_binding = recomputed_binding(frame, node, since, input_from..input.height(), rebind_window)?;
        work(input.height());
        let output = crate::exec::execute_frame_in(frame, node, bytes.saturating_add(self.inner.computed_state_bytes(name)), self.budget)?;
        let tail = output.slice(input_from, output.len())?;
        self.publish_recomputed(name, node, (from, &tail, !restarts), CacheStates::Unchanged, Vec::new(), source_binding)
    }

    fn publish_recomputed(
        &mut self, name: &str, node: &Ast, (from, tail, continues): (usize, &Column, bool),
        states: CacheStates<'_>, anchors: Vec<Checkpoint>, source_binding: Option<CheckpointBinding>,
    ) -> Result<()> {
        if let Some(binding) = source_binding.as_ref().filter(|binding| {
            self.inner.computed_binding_key(name) != Some(binding.key.as_ref())
        }) {
            let reach = crate::lookback::reach(node);
            let endpoints = match states {
                CacheStates::Endpoints(states) => states,
                _ => [None, None],
            };
            if !reach.history.recursive() {
                return self.inner.publish_computed_in(name, CachePublication::RebindWindow {
                    from, tail, states: endpoints, source_binding: binding,
                }, self.budget);
            }
            if from == 0 && tail.len() == self.inner.height() {
                let options = binding.options;
                return self.inner.publish_computed_in(name, CachePublication::Install {
                    values: tail.clone(),
                    directive: node.clone(),
                    reach,
                    states: endpoints,
                    anchors,
                    options,
                    binding_key: Arc::clone(&binding.key),
                    source_binding,
                }, self.budget);
            }
            return self.inner.publish_computed_in(name, CachePublication::Rows {
                from, tail, continues, states: CacheStates::Endpoints(endpoints), anchors, pending: None, source_binding,
            }, self.budget);
        }
        self.inner.publish_computed_in(name, CachePublication::Rows {
            from, tail, continues, states, anchors, pending: None, source_binding,
        }, self.budget)
    }

    /// The absolute row whose checkpoint the next drop of a bounded frame's head keeps for
    /// cached recursion `name`, when it is not kept yet: the drop keeps the
    /// frame's last `capacity` rows of twice that, so its head is `capacity` rows on.
    fn pending_row(&self, name: &str, reach: Reach, from: usize) -> Option<usize> {
        self.pending_boundary(reach, from).filter(|&at| !self.inner.has_computed_pending(name, at))
    }

    fn pending_boundary(&self, reach: Reach, from: usize) -> Option<usize> {
        pending_boundary_in(self.inner, self.window, reach, from)
    }
}

fn pending_boundary_in(
    inner: &LiveFrame,
    window: Option<CacheWindow>,
    reach: Reach,
    from: usize,
) -> Option<usize> {
    let w = window.as_ref().filter(|_| reach.history.recursive())?;
    // Compare frame-relative rows first: an ordinary append is already past
    // this boundary and needs neither absolute-coordinate sums nor an owner read.
    let row = (w.capacity - 1).saturating_add(reach.resume);
    if row < from || row >= inner.height() {
        return None;
    }
    inner.origin().checked_add(row)
}

mod replay_publish;
use replay_publish::replay_column_in;

mod resume_prep;
use resume_prep::{
    lead_bytes, position_error, prepare_resume, publication_binding, recomputed_binding,
    window_history_lost, ResumeSpan,
};

/// Replay and publish a cache tail on a [`LiveFrame`] with an explicit publication budget.
pub(crate) fn replay_cached_live(
    frame: &mut LiveFrame,
    name: &str,
    node: &Ast,
    range: (usize, usize, usize),
    pending: Option<usize>,
    budget: &mut MemoryBudget,
) -> Result<()> {
    let options = frame.computed_options(name).ok_or_else(position_error)?;
    replay_column_in(frame, None, name, node, range, pending, options, budget)
}

pub(crate) use install::{execute_at_in, install_computed_live};

#[cfg(test)]
mod work_tests;

#[cfg(test)]
mod ring_budget_tests;

#[cfg(test)]
mod budget_lifecycle_tests;
