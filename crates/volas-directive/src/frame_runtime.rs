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
    advance_cached_with(frame, name, node, position, led, budget).map(|(value, _)| value)
}

fn advance_cached_with(
    frame: &mut LiveFrame, name: &str, node: &Ast, position: (usize, usize), led: Option<&LiveFrame>,
    budget: &mut MemoryBudget,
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
        let workspace = budget.workspace("cache row advance");
        let binding = history::source_binding(Frame::live(frame, &workspace).with_options(options), node, since, frame.height())?;
        let resident = frame.uncovered_resident_in(budget)?
            + led.map_or(0, LiveFrame::materialized_lead_bytes);
        let span = ResumeSpan {
            rows: row..row + 1, since, mark: None, resident, replay_only: false,
        };
        let Some(mut prepared) = prepare_resume(input, node, prior, span, options, budget)? else {
            return Ok((None, StepOutcome::NotApplicable));
        };
        let value = prepared.output.numeric_scalar_at(0)?;
        prepared.reservation.release();
        let Some(from) = next.checked_sub(frame.origin()) else { return Ok((None, StepOutcome::NotApplicable)); };
        let publication = CachePublication::Rows {
            from, tail: &prepared.output, continues: true,
            states: CacheStates::Endpoints(publication_endpoints(prepared.states, frame.height())),
            anchors: Vec::new(), pending: None, source_binding: Some(binding),
        };
        frame.publish_computed_in(name, publication, budget)?;
        return Ok((Some(value), StepOutcome::Stepped));
    }
    let mut outcome = StepOutcome::NotApplicable;
    let advance = |frame: &LiveFrame, session: &mut crate::live::CacheSession<'_>| {
        work(1);
        outcome = scalar::advance(session, led.unwrap_or(frame), node, position, options)?;
        Ok(())
    };
    let value = frame.advance_computed_in(name, budget, advance)?;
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
        return window_context_is_exact(df, node, (input.origin(), target, 0), options, resident, budget);
    }
    let ws = budget.workspace("frame slice bytes");
    let (slice_df, bytes) = df.slice_data_for_execution(retained, height, &ws, resident)?;
    window_context_is_exact(
        &slice_df,
        node,
        (input.origin() + retained, target, 0),
        options,
        bytes.saturating_add(resident),
        budget,
    )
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
        let out_bytes = values.allocated_bytes();
        scope.commit_net(values.len(), out_bytes, "retained cache column")?;
    } else {
        let ws = scope.workspace("retained cache tail");
        values = crate::exec::slice_operand(&values, vr - start, values.len(), &ws)?;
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

mod refresh;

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
pub(crate) use resume_prep::validate_restored_window;
use resume_prep::{
    position_error, prepare_resume, publication_binding, recomputed_binding,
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

pub use install::execute_at_in;
pub(crate) use install::install_computed_live;

#[cfg(test)]
mod work_tests;

#[cfg(test)]
mod ring_budget_tests;

#[cfg(test)]
mod budget_lifecycle_tests;
