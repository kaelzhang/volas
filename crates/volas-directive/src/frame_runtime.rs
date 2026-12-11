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
//! Every one-row step goes through the core's one entry
//! (`DataFrame::advance_computed`, see [`advance_cached`]). A new row resumes from the
//! first in one step; a replaced last row first drops back to the second
//! (`DataFrame::invalidate_computed_forming_row`) and resumes from it — so a refresh
//! never re-steps or recomputes the rows before the stale ones.
//!
//! A refresh of one cached column is one transaction: a multi-row resume, a recovered
//! slice state and the anchors it passes are prepared aside and published together
//! with the values, so a failure at any row leaves the column, its cursor, its
//! continuation and its history exactly as they were. A recursion whose
//! history starts before the frame's row 0 (a bounded window dropped its head) is
//! recomputed only by replaying its checkpoint (`volas_core::Checkpoint`); without one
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

use std::borrow::Cow;
use std::sync::Arc;

use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan};
use volas_core::{Column, DataFrame, IndicatorOptions, MemoryBudget, Result, Scalar, VolasError};

use crate::exec_resume::history::{self, anchors_bytes, checkpoint_bytes};
use crate::exec_resume::plan::{DirectiveExecPlan, ExecMode};
use crate::exec_resume::publication_endpoints;
use crate::exec_resume::state::ring::{self as scalar, StepOutcome};
use crate::exec_resume::window_context::window_context_is_exact;
use crate::live::{
    CachePublication, CacheStates, CarriedStates, Checkpoint, CheckpointBinding, History,
    LiveFrame, RawCheckpointRebind, Reach, StateBuffer,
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
#[derive(Clone, Copy)]
pub struct CacheWindow {
    pub retained_start: usize,
    pub visible_start: usize,
    pub capacity: usize,
}

/// Advance cached column `name` of `frame` by its next row, `position` (the row and
/// where its history starts, in `led`'s rows when given: the frame preceded by rows
/// of its lead). The core lends the column's continuation for this one call
/// ([`DataFrame::advance_computed`]): a recurrence advances its live session (a
/// warm-up included), other scalar continuations their rolling tails, and the
/// row is published with it. `None` when the column has no row to advance or the
/// step declines.
#[doc(hidden)]
pub fn advance_cached(
    frame: &mut LiveFrame, name: &str, node: &Ast, position: (usize, usize), led: Option<&LiveFrame>,
) -> Result<Option<Scalar>> {
    advance_cached_with(frame, name, node, position, led, None).map(|(value, _)| value)
}

#[cfg(test)]
pub(crate) fn advance_cached_in(
    frame: &mut LiveFrame, name: &str, node: &Ast, position: (usize, usize), led: Option<&LiveFrame>,
    workspace: &AdmittedWorkspace,
) -> Result<Option<Scalar>> {
    advance_cached_with(frame, name, node, position, led, Some(workspace)).map(|(value, _)| value)
}

fn advance_cached_with(
    frame: &mut LiveFrame, name: &str, node: &Ast, position: (usize, usize), led: Option<&LiveFrame>,
    workspace: Option<&AdmittedWorkspace>,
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
        let binding = history::source_binding(Frame::from(input).with_proof(frame).with_options(options), node, since, row + 1)?;
        let resident = prior.allocated_bytes() + frame.computed_resume_resident(name) + led.map_or(0, lead_bytes);
        let span = ResumeSpan { rows: row..row + 1, since, mark: None, resident, replay_only: false };
        let mut budget = match workspace {
            Some(ws) => MemoryBudget::with_cap(Some(ws.remaining_bytes().unwrap_or(0))),
            None => MemoryBudget::host_default(),
        };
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
    let value = match workspace {
        Some(workspace) => frame.advance_computed_in(name, workspace, advance)?,
        None => frame.advance_computed(name, advance)?,
    };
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
    frame: &mut LiveFrame, only: Option<&str>, window: Option<CacheWindow>,
) -> (bool, Result<()>) {
    let mut runtime = CacheRefresh { inner: frame, window, observe: false };
    let mut published = false;
    let result = runtime.refresh(only, &mut published);
    (published, result)
}

/// Refresh each stale cached column whose first output is not known yet, so the
/// frame records its warm-up position before a bounded window can drop the rows it
/// read. A column that has one stays lazy. An error stays deferred to the column's
/// next read; the valid prefix before the failing row is still published, so it is
/// never lost. Report whether any column was published.
pub(crate) fn observe_cold(frame: &mut LiveFrame, window: Option<CacheWindow>) -> bool {
    let mut published = false;
    for name in frame.cold_stale_computed_names() {
        let mut runtime = CacheRefresh { inner: frame, window, observe: true };
        // The error is the column's own and is raised again by its next read.
        let _ = runtime.refresh(Some(&name), &mut published);
    }
    published
}

struct CacheRefresh<'a> {
    inner: &'a mut LiveFrame,
    window: Option<CacheWindow>,
    /// Publish the valid prefix of a cold column whose refresh fails.
    observe: bool,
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
            let result = self.refresh_column(&stale.name, node, Stale::of(&stale), height, cold, options);
            match result {
                Ok(()) => *published = true,
                Err(error @ VolasError::Memory(_)) => return Err(error),
                Err(error) if cold => {
                    self.refresh_cold(&stale.name, node, height, error, published, options)?
                }
                Err(error) => return Err(error),
            }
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
        if !matches!(error, VolasError::Overflow(_) | VolasError::PrecisionLoss(_))
            || !self.restarts_retained(Stale::of(&stale))
        {
            return Err(error);
        }
        self.refresh_column(name, node, Stale::of(&stale), height, false, options)?;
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
        let source_binding = publication_binding(
            Frame::from(&staged).with_proof(self.inner).with_options(options), node, since, done, vr,
        )?;
        self.inner.publish_computed(name, CachePublication::Rows {
            from: vr, tail: &tail, continues: false, states: CacheStates::Endpoints(states), anchors: Vec::new(), pending: None, source_binding,
        })?;
        Ok(true)
    }

    /// Rows `[0, end)` staged and refreshed exactly, or `None` when that refresh fails.
    fn refresh_prefix(&mut self, name: &str, end: usize) -> Result<Option<LiveFrame>> {
        #[cfg(test)]
        STAGED_PREFIXES.with(|count| count.set(count.get() + 1));
        let mut staged = self.inner.stage_prefix(name, end)?;
        let mut runtime = CacheRefresh { inner: &mut staged, window: self.window, observe: false };
        let stale = runtime.inner.shared_stale_computed_columns(Some(name)).next().expect("a staged prefix is stale");
        let node = &stale.directive;
        let options = runtime.inner.computed_options(name).ok_or_else(position_error)?;
        match runtime.refresh_column(name, node, Stale::of(&stale), end, true, options) {
            Ok(()) => Ok(Some(staged)),
            Err(error @ VolasError::Memory(_)) => Err(error),
            Err(_) => Ok(None),
        }
    }

    /// Whether a finite window restarts at the retained rows: its stale cursor still
    /// refers to rows before them, whose outputs no visible or continued row reads.
    fn restarts_retained(&self, Stale { reach, vr, since, .. }: Stale) -> bool {
        self.window.is_some_and(|window| {
            let retained = window.retained_start;
            matches!(reach.history, History::Window | History::Accumulating)
                && since < self.inner.origin() + retained && vr < retained.saturating_add(reach.lead())
        })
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
        if !reach.history.recursive() && (self.inner.is_stale_by_write() || height - vr > 1)
            && self.inner.computed_binding_key(name) != Some(history::key_for(self.inner, node)?.as_ref())
        {
            // The protected prefix survived the schema change. Recompute the stale
            // suffix from exact raw context before publishing any new endpoints.
            stale.rebind_window = true;
            return self.recompute_stale(name, node, stale, height, options);
        }
        // A protected prefix can leave a valid endpoint under the old schema.
        // Rebind its hidden raw boundary before attempting to lend that endpoint.
        if since < origin && self.inner.is_stale_by_write()
            && self.inner.computed_checkpoint(name).is_some_and(|point| history::raw_boundary_schema_changed(self.inner, point))
        {
            let pending = self.pending_boundary(reach, 0);
            return self.replay_column(name, node, (vr, height, since), pending, options, &mut MemoryBudget::host_default());
        }
        if !exact && self.restarts_retained(stale) {
            let retained = self.window.expect("a retained restart has a window").retained_start;
            return self.refresh_retained_window(name, node, vr, retained, height, options);
        }
        let carried = crate::exec::uses_resume_cache(node, options)
            || matches!(node.continuation(), crate::types::Continuation::Chain(_));
        let can_resume = (warm || carried) && vr >= node.resume_inputs();
        let recovered = if can_resume && !has_state && vr > 0 && reach.history.recursive() {
            crate::replay::stage_states_at(self.inner, name, vr)?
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
            (rows > 0).then(|| self.inner.led(self.inner, rows)).transpose()?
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
        if since < origin && led.is_none() && reach.history.recursive()
            && self.inner.computed_checkpoint(name).is_some()
        {
            let pending = self.pending_row(name, reach, 0);
            return self.replay_column(
                name, node, (vr, height, since), pending, options, &mut MemoryBudget::host_default(),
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
            advance_cached_with(self.inner, name, node, (from_row + offset, since), led, None)?.1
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
            Some((CarriedStates { last: Some(words), .. }, anchors)) => (Some(StateBuffer::try_from(words)?), anchors),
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
        let source_binding = publication_binding(
            Frame::from(input).with_proof(self.inner).with_options(options), node, since, rows.end, rows.start,
        )?;
        let resident = StateBuffer::resident_bytes([Some(&prior), self.inner.computed_resume_buffer(name)])
            + self.inner.computed_resume_resident(name) + led.map_or(0, lead_bytes);
        let mark = pending.map(|row| row + 1 - input.origin());
        let span = ResumeSpan { rows, since, mark, resident, replay_only };
        let Some(prepared) = prepare_resume(
            input, node, &prior, span, options, &mut MemoryBudget::host_default(),
        )? else {
            return Ok(false);
        };
        let states = publication_endpoints(prepared.states, height);
        self.inner.publish_computed(name, CachePublication::Rows {
            from: from_row, tail: &prepared.output, continues: from_row == 0 && since < origin,
            states: CacheStates::Endpoints(states), anchors, pending: prepared.pending, source_binding,
        })?;
        Ok(true)
    }

    fn refresh_retained_window(&mut self, name: &str, node: &Ast, vr: usize, start: usize, height: usize, options: IndicatorOptions) -> Result<()> {
        let resident = self.inner.computed_state_bytes(name);
        let since = self.inner.computed_since(name).ok_or_else(position_error)?;
        let source_binding = publication_binding(Frame::from(&*self.inner).with_options(options), node, since, height, vr)?;
        let retained = (start > 0).then(|| {
                self.inner.frame().slice_data_for_execution(start, height, None, resident)
            })
            .transpose()?;
        let (input, input_origin, bytes) = retained.as_ref().map_or(
            (self.inner.frame(), self.inner.origin(), 0),
            |(input, bytes)| (input, self.inner.origin() + start, *bytes),
        );
        work(input.height());
        let (mut values, state, before, _) = crate::exec_resume::execute_for_live_cache_in(
            Frame::from(input).with_origin(input_origin).with_proof(self.inner).with_options(options),
            node,
            resident.saturating_add(bytes),
            &mut MemoryBudget::host_default(),
        )?;
        let exact = input_origin == since;
        drop(retained);
        if vr < start {
            let endpoints: u128 = [&state, &before].into_iter().flatten().map(|state| state.allocated_bytes()).sum();
            values = values.prepend_missing_in_budget(
                start - vr,
                resident.saturating_add(endpoints),
                &mut MemoryBudget::host_default(),
            )?;
        } else {
            values = values.slice(vr - start, values.len())?;
        }
        // The column's history and its first output stay: a restart at the retained
        // rows only leaves the rows before them without values.
        let endpoints = if exact {
            publication_endpoints([state, before], height)
        } else { [None, None] };
        self.inner.publish_computed(name, CachePublication::Rows {
            from: vr, tail: &values, continues: true, states: CacheStates::Endpoints(endpoints), anchors: Vec::new(), pending: None, source_binding,
        })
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
            let (window, bytes) = df.frame().slice_data_for_execution(vr - win, height, None, resident)?;
            if window_context_is_exact(&window, node, win, options, bytes.saturating_add(resident))? {
                return self.publish_window(name, node, Some((&window, df.origin() + (vr - win))), (stale, win), options, bytes);
            }
        }
        if !held {
            if !reach.history.recursive() {
                if window_context_is_exact(df.frame(), node, vr, options, df.computed_state_bytes(name))? {
                    return self.publish_window(name, node, None, (stale, vr), options, 0);
                }
                let rows = df.lead_rows().min(df.origin() - since);
                if rows > 0 {
                    let led = df.led(df, rows)?;
                    return self.refresh_led(name, node, led, stale, height, options);
                }
            }
            if rebind_window {
                return Err(window_history_lost(df, name));
            }
            // The rows the recursion started on are gone: replay its checkpoint.
            // Replay may pass rows before the stale tail.
            let pending = self.pending_row(name, reach, 0);
            return self.replay_column(name, node, (vr, height, since), pending, options, &mut MemoryBudget::host_default());
        }
        // Cold / warm-up / no resume: recompute the column and capture both states.
        // Inside warm-up (`vr < lb`) the whole column is rewritten, re-applying the
        // full-series warm-up mask to the early rows, so they are frozen correctly when
        // the resume takes over at the warm boundary; past it only the stale tail is
        // (the rows before are exact — and a head-dropped slice's carried head is not
        // reproducible from its own rows).
        let from = if warm || rebind_window { vr } else { 0 };
        let publication_since = if from == 0 { df.origin() } else { since };
        let source_binding = publication_binding(Frame::from(df).with_options(options), node, publication_since, height, from)?;
        work(df.height());
        let (recomputed, state, before, anchors) =
            crate::exec_resume::execute_for_live_cache_in(
                Frame::from(df).with_options(options), node, df.computed_state_bytes(name),
            &mut MemoryBudget::host_default(),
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
                if window_context_is_exact(led.frame(), node, vr + off, options, resident)? {
                    return self.publish_window(name, node, Some((led.frame(), led.origin())), (stale, vr + off), options, bytes);
                }
                let base = &*self.inner;
                let rows = base.lead_rows().min(base.origin() - since);
                if rows > off {
                    drop(led);
                    let extended = base.led(base, rows)?;
                    return self.refresh_led(name, node, extended, stale, height, options);
                }
            }
            if rebind_window {
                return Err(window_history_lost(self.inner, name));
            }
            drop(led);
            return self.replay_column(name, node, (vr, height, since), None, options, &mut MemoryBudget::host_default());
        }
        if rebind_window {
            return self.publish_window(name, node, Some((led.frame(), led.origin())), (stale, vr + off), options, bytes);
        }
        let from = if warm { vr } else { 0 };
        let source_binding = publication_binding(
            Frame::from(&led).with_proof(self.inner).with_options(options), node, since, height + off, from + off,
        )?;
        work(led.height());
        let (recomputed, state, before, anchors) =
            crate::exec_resume::execute_for_live_cache_in(
                Frame::from(&led).with_proof(self.inner).with_options(options), node, resident,
            &mut MemoryBudget::host_default(),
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
        let frame = Frame::from(input).with_origin(input_origin).with_proof(self.inner).with_options(options);
        let source_binding = recomputed_binding(frame, node, since, input_from..input.height(), rebind_window)?;
        work(input.height());
        let output = crate::exec::execute_frame(frame, node, bytes.saturating_add(self.inner.computed_state_bytes(name)))?;
        let tail = output.slice(input_from, output.len())?;
        self.publish_recomputed(name, node, (from, &tail, !restarts), CacheStates::Unchanged, Vec::new(), source_binding)
    }

    fn publish_recomputed(
        &mut self, name: &str, node: &Ast, (from, tail, continues): (usize, &Column, bool),
        states: CacheStates<'_>, anchors: Vec<Checkpoint>, source_binding: Option<CheckpointBinding>,
    ) -> Result<()> {
        if let Some(binding) = source_binding.as_ref().filter(|binding| {
            self.inner.computed_binding_key(name) != Some(binding.key.as_ref())
                && !crate::lookback::reach(node).history.recursive()
        }) {
            let states = match states {
                CacheStates::Endpoints(states) => states,
                _ => [None, None],
            };
            return self.inner.publish_computed(name, CachePublication::RebindWindow {
                from, tail, states, source_binding: binding,
            });
        }
        self.inner.publish_computed(name, CachePublication::Rows {
            from, tail, continues, states, anchors, pending: None, source_binding,
        })
    }

    /// The absolute row whose checkpoint the next drop of a bounded frame's head keeps for
    /// cached recursion `name`, when it is not kept yet: the drop keeps the
    /// frame's last `capacity` rows of twice that, so its head is `capacity` rows on.
    fn pending_row(&self, name: &str, reach: Reach, from: usize) -> Option<usize> {
        self.pending_boundary(reach, from).filter(|&at| !self.inner.has_computed_pending(name, at))
    }

    fn pending_boundary(&self, reach: Reach, from: usize) -> Option<usize> {
        let w = self.window.as_ref().filter(|_| reach.history.recursive())?;
        if w.capacity == 0 {
            return None;
        }
        // Compare frame-relative rows first: an ordinary append is already past
        // this boundary and needs neither absolute-coordinate sums nor an owner read.
        let row = (w.capacity - 1).saturating_add(reach.resume);
        if row < from || row >= self.inner.height() {
            return None;
        }
        self.inner.origin().checked_add(row)
    }

    /// Recompute recursive column `name`, whose history starts before the frame's row 0,
    /// by replaying its checkpoint over the rows after it — up to the row before the last,
    /// then the last — leaving both states (and the checkpoint of `pending`, the row the
    /// next drop of the head keeps, when the rows pass it). The rows up to the checkpoint
    /// keep their values, so they must be ones the frame vouches for: still valid (the
    /// first `vr`), or hidden (before the visible rows, which no write reaches). Without
    /// such a checkpoint (a slice carries none; a bounded window keeps one for each
    /// declared recursion) the frame does not hold the history the values depend on, and
    /// the recompute raises.
    #[inline(never)]
    fn replay_column(
        &mut self,
        name: &str,
        node: &Ast,
        (vr, height, since): (usize, usize, usize),
        pending: Option<usize>,
        options: IndicatorOptions,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        budget.transient(|budget| {
            let lost = || {
                VolasError::Shape(format!(
                    "cannot recompute '{name}' exactly: each of its values depends on every row \
                     before it, and this frame no longer holds the rows its history started on (a \
                     slice continues a recursive column only from its carried state, which a write \
                     discards; a windowed frame keeps the history of the directives declared in \
                     max_lookback). Recompute it on the frame that holds its whole history."
                ))
            };
            // over the frame's lead too, when it keeps one: an operand of the recursion reads
            // the rows before row 0 (a checkpoint at a selection's boundary replays from row 0)
            let base = &*self.inner;
            let origin = base.origin();
            let absolute_end = origin.checked_add(height).ok_or_else(position_error)?;
            let lead = base.lead_rows();
            let mut plan = MaterializationPlan::new("checkpoint replay publication", height.saturating_add(lead));
            let owner = AdmittedWorkspace::owner_bytes();
            let slot = plan.push_workspace(0, owner);
            let (plan, workspace) = plan.admit_with_conditional_workspace(budget, slot)?;
            plan.finish();
            let led = (lead > 0).then(|| crate::live::lead_frame_in(base, lead, &workspace, owner)).transpose()?;
            let led_bytes = led.as_ref().map_or(0, lead_bytes);
            let df = led.as_ref().unwrap_or(base);
        let off = origin.checked_sub(df.origin()).ok_or_else(position_error)?;
        let end = absolute_end.checked_sub(df.origin()).ok_or_else(position_error)?;
        work(end);
        workspace.check(end, owner + led_bytes)?;
        let frame = Frame::from(df).with_proof(base).with_storage(Some(&workspace)).with_resident(owner + led_bytes).with_options(options);
        // an input the directive cannot read (an int64 past 2^53) is its own error — in the
        // rows the frame holds, or in those dropped without a checkpoint
        let fail = || match self.inner.computed_history_lost(name) {
            Some(e) => e.clone(),
            None => match DirectiveExecPlan::prepare(Some(frame), node, df.height(), ExecMode::Stateless, Default::default(), 0)
                .admit_replay(frame, None::<std::iter::Empty<usize>>)
                .and_then(|_| crate::exec::evaluate_node(frame, node.node())) {
                Err(e) => e,
                Ok(_) => lost(),
            },
        };
        let vouched = vr.max(self.window.map_or(0, |w| w.visible_start));
        if let Some(old) = base.computed_checkpoint(name) {
            let input = frame.with_resident(checkpoint_bytes(old));
            if let Some(boundary) = history::widen_raw_boundary(input, node, since, old)? {
                let pending = pending.or_else(|| self.pending_boundary(crate::lookback::reach(node), 0));
                let prepared = prepare_raw_rebind(
                    base,
                    input,
                    node,
                    old,
                    boundary,
                    (origin, height, since, end),
                    pending,
                    options,
                    &fail,
                )?;
                drop((led, workspace));
                return self.publish_raw_rebind(name, prepared, budget);
            }
        }
        let (checkpoint, anchors) = match self
            .inner
            .computed_checkpoint(name)
            .filter(|cp| cp.at < origin + vouched)
        {
            Some(cp) if cp.at + 1 >= origin => (Cow::Borrowed(cp), Vec::new()),
            // the nearest point of the history before row 0 a selection keeps (a checkpoint,
            // or the history's start, with the rows after it in its lead): replayed to the
            // row before row 0
            _ => {
                let at = origin.checked_sub(1).ok_or_else(fail)?;
                let (point, anchors) = crate::replay::stage_checkpoint_at_in(base, name, frame, at, budget)?.ok_or_else(fail)?;
                (Cow::Owned(point), anchors)
            }
        };
        // the frame's first row the replay writes (the rows before it keep their values)
        let from = (checkpoint.at + 1).checked_sub(origin).ok_or_else(fail)?;
        let source_binding = publication_binding(frame, node, since, end, from + off)?;
        let anchor_resident = anchors_bytes(&anchors, anchors.capacity());
        let boundary_resident = checkpoint_bytes(checkpoint.as_ref());
        let frame = frame.with_resident(anchor_resident + boundary_resident);
        if checkpoint.state.is_none() {
            let (tail, after, before, kept) =
                prepare_raw_replay(frame, node, &checkpoint, (height, end), pending, &fail)?;
            drop((led, checkpoint, workspace));
            return self.publish_raw_replay(name, from, tail, [after, before], kept, anchors, source_binding, budget);
        }
        let (tail, points, sealed) = prepare_stateful_replay(
            frame,
            node,
            &checkpoint,
            (df.origin(), from + off, end, since),
            pending,
            &fail,
        )?;
        drop((led, checkpoint, workspace));
        self.publish_stateful_replay(name, from, height, tail, points, sealed, pending, anchors, source_binding, budget)
        })
    }

    #[expect(clippy::too_many_arguments, reason = "staged raw replay publication")]
    fn publish_raw_replay(
        &mut self,
        name: &str,
        from: usize,
        tail: Column,
        [after, before]: [Option<volas_compute::StateWords>; 2],
        kept: Option<Checkpoint>,
        anchors: Vec<Checkpoint>,
        source_binding: Option<CheckpointBinding>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        budget.transient(|publication| {
            let raw_resident = kept.as_ref().map_or(0, |point| {
                point.raw.iter().map(|(_, col)| col.storage_bytes()).sum()
            });
            publication.charge_persistent(tail.len(), raw_resident, "staged replay checkpoints")?;
            self.inner.publish_computed(name, CachePublication::Rows {
                from, tail: &tail, continues: true,
                states: CacheStates::Replay { states: [after.as_ref(), before.as_ref()], pending: kept.as_ref(), budget: publication },
                anchors, pending: None, source_binding,
            })
        })
    }

    #[expect(clippy::too_many_arguments, reason = "staged stateful replay publication")]
    fn publish_stateful_replay(
        &mut self,
        name: &str,
        from: usize,
        height: usize,
        tail: Column,
        points: [Option<Checkpoint>; 3],
        sealed: Option<Checkpoint>,
        pending: Option<usize>,
        anchors: Vec<Checkpoint>,
        source_binding: Option<CheckpointBinding>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let kept = pending.and_then(|p| points.iter().flatten().find(|cp| cp.at == p));
        let [_, before, last] = &points;
        let states = [last, before].map(|point| point.as_ref().and_then(|point| point.state.as_ref()));
        let states = publication_endpoints(states, height);
        budget.transient(|publication| {
            self.inner.publish_computed(name, CachePublication::Rows {
                from, tail: &tail, continues: true,
                states: CacheStates::Replay { states, pending: sealed.as_ref().or(kept), budget: publication },
                anchors, pending: None, source_binding,
            })
        })
    }

    fn publish_raw_rebind(
        &mut self,
        name: &str,
        prepared: PreparedRawRebind,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let PreparedRawRebind {
            previous_boundary,
            boundary,
            source_binding,
            values,
            after,
            before,
            kept,
            anchors,
        } = prepared;
        self.inner.publish_computed(
            name,
            CachePublication::RebindRaw(RawCheckpointRebind {
                previous_boundary: &previous_boundary,
                boundary,
                source_binding: &source_binding,
                values,
                states: [after.as_ref(), before.as_ref()],
                pending: kept.as_ref(),
                anchors,
                budget,
            }),
        )
    }
}

mod resume_prep;
use resume_prep::{
    lead_bytes, position_error, prepare_raw_rebind, prepare_raw_replay, prepare_resume,
    prepare_stateful_replay, publication_binding, recomputed_binding,
    window_history_lost,
    PreparedRawRebind, ResumeSpan,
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
    CacheRefresh { inner: frame, window: None, observe: false }.replay_column(name, node, range, pending, options, budget)
}

/// Evaluate and install a directive as a cached column on a [`LiveFrame`].
pub(crate) fn install_computed_live(
    frame: &mut LiveFrame,
    name: &str,
    ast: Ast,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
) -> Result<()> {
    let mut scope = budget.scope();
    let prepared = PreparedCache::prepare_in(frame, &ast, name, 0, options, &mut scope)?;
    prepared.publish_in(frame, &mut scope)?;
    scope.commit();
    Ok(())
}

#[cfg(test)]
mod work_tests;

#[cfg(test)]
mod ring_budget_tests;

#[cfg(test)]
mod budget_lifecycle_tests;
