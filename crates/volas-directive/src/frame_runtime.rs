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

use volas_core::{Checkpoint, CheckpointRef, Column, DataFrame, DType, MemoryBudget, Result, Validity, VolasError};
use volas_core::dataframe::{CachePublication, CacheStates, StateBuffer};
use crate::exec::{checkpoint, resume_cache};
use crate::exec_resume::history::{self, anchors_bytes, checkpoint_bytes};
use crate::exec_resume::plan::{DirectiveExecPlan, ExecMode};
use crate::exec_resume::scalar::{self, StepOutcome};
use crate::operands::Frame;
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan};
use crate::types::Ast;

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
    reach: volas_core::Reach,
    vr: usize,
    since: usize,
    warm: bool,
}

impl Stale {
    fn of<Name>(stale: &volas_core::StaleComputed<Name>) -> Self {
        Self { reach: stale.reach, vr: stale.valid_rows, since: stale.since, warm: stale.warm }
    }
}

/// A computed result ready to install under its bound identity.
pub struct PreparedCache {
    name: String,
    directive: volas_core::Directive,
    reach: volas_core::Reach,
    values: Column,
    states: [Option<StateBuffer>; 2],
    anchors: Vec<Checkpoint>,
}

impl PreparedCache {
    /// Compute the values and history without touching the destination frame. The
    /// whole frame is read, so a first output in rows a window already hides is kept
    /// as the column's warm-up position. A finite window whose inexact input has
    /// expired is computed over the retained rows instead.
    pub fn prepare(input: &DataFrame, node: &std::sync::Arc<Ast>, name: &str, retained: usize) -> Result<Self> {
        let reach = crate::lookback::reach(node);
        let (values, state, before, anchors) = match crate::exec::execute_for_live_cache(input, node, 0) {
            Err(VolasError::Overflow(_)) if reach.history == volas_core::History::Window && retained > 0 => {
                retained_cache(input, node, retained)?
            }
            result => result?,
        };
        Ok(Self { name: name.to_owned(), directive: node.clone(), reach, values, states: [state, before], anchors })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return the values when the caller's existing identity owns this name.
    pub fn into_values(self) -> (String, Column) {
        (self.name, self.values)
    }

    pub fn publish(self, frame: &mut DataFrame) -> Result<String> {
        let Self { name, directive, reach, values, states, anchors } = self;
        frame.publish_computed(&name, CachePublication::Install { values, directive, reach, states, anchors })?;
        Ok(name)
    }
}

type CachePass = (Column, Option<StateBuffer>, Option<StateBuffer>, Vec<Checkpoint>);

/// The retained rows of a finite window, computed after its whole input was refused:
/// the rows a window hides keep no value.
#[cold]
#[inline(never)]
fn retained_cache(input: &DataFrame, node: &Ast, retained: usize) -> Result<CachePass> {
    let (sliced, resident) = input.slice_data_for_execution(retained, input.height(), None, 0)?;
    let (values, state, before, anchors) = crate::exec::execute_for_live_cache(&sliced, node, resident)?;
    drop(sliced);
    let resident = StateBuffer::resident_bytes([state.as_ref(), before.as_ref()]);
    Ok((values.prepend_missing(retained, resident)?, state, before, anchors))
}

/// Row bounds of the frame's retained window, when it has one.
#[doc(hidden)]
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
    frame: &mut DataFrame, name: &str, node: &Ast, position: (usize, usize), led: Option<&DataFrame>,
) -> Result<Option<f64>> {
    advance_cached_with(frame, name, node, position, led, None).map(stepped_value)
}

#[cfg(test)]
pub(crate) fn advance_cached_in(
    frame: &mut DataFrame, name: &str, node: &Ast, position: (usize, usize), led: Option<&DataFrame>,
    workspace: &AdmittedWorkspace,
) -> Result<Option<f64>> {
    advance_cached_with(frame, name, node, position, led, Some(workspace)).map(stepped_value)
}

fn stepped_value(outcome: StepOutcome) -> Option<f64> {
    match outcome {
        StepOutcome::Stepped(value) => Some(value),
        StepOutcome::NotApplicable | StepOutcome::Declined => None,
    }
}

fn advance_cached_with(
    frame: &mut DataFrame, name: &str, node: &Ast, position: (usize, usize), led: Option<&DataFrame>,
    workspace: Option<&AdmittedWorkspace>,
) -> Result<StepOutcome> {
    let mut outcome = StepOutcome::NotApplicable;
    let advance = |frame: &DataFrame, session: &mut volas_core::dataframe::CacheSession<'_>| {
        work(1);
        outcome = scalar::advance(session, led.unwrap_or(frame), node, position)?;
        Ok(())
    };
    let published = match workspace {
        Some(workspace) => frame.advance_computed_in(name, workspace, advance)?,
        None => frame.advance_computed(name, advance)?,
    };
    debug_assert_eq!(published.map(f64::to_bits), stepped_value(outcome).map(f64::to_bits));
    Ok(outcome)
}

/// Refresh each requested stale column. Report whether any column was published,
/// including when a later column returns an error.
pub fn refresh_cached(
    frame: &mut DataFrame, only: Option<&str>, window: Option<CacheWindow>,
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
pub fn observe_cold(frame: &mut DataFrame, window: Option<CacheWindow>) -> bool {
    let mut published = false;
    for name in frame.cold_stale_computed_names() {
        let mut runtime = CacheRefresh { inner: frame, window, observe: true };
        // The error is the column's own and is raised again by its next read.
        let _ = runtime.refresh(Some(&name), &mut published);
    }
    published
}

struct CacheRefresh<'a> {
    inner: &'a mut DataFrame,
    window: Option<CacheWindow>,
    /// Publish the valid prefix of a cold column whose refresh fails.
    observe: bool,
}

impl CacheRefresh<'_> {
    fn refresh(&mut self, only: Option<&str>, published: &mut bool) -> Result<()> {
        let height = self.inner.height();
        for stale in self.inner.shared_stale_computed_columns(only) {
            let node = stale.directive.downcast_ref::<Ast>().expect("cached directive is bound");
            let cold = stale.first_present.is_none();
            // A column without a first output yet reads its whole stale range: a
            // restart at the retained rows would skip the output that ends its warm-up.
            let result = self.refresh_column(&stale.name, node, Stale::of(&stale), height, stale.state_ready, cold);
            match result {
                Ok(()) => *published = true,
                Err(error) if cold => self.refresh_cold(&stale.name, node, height, error, published)?,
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
        &mut self, name: &std::sync::Arc<str>, node: &Ast, height: usize, error: VolasError, published: &mut bool,
    ) -> Result<()> {
        if self.observe && self.publish_valid_prefix(name, height)? {
            *published = true;
        }
        let stale = self.inner.shared_stale_computed_columns(Some(name)).next().expect("a failed column stays stale");
        if !self.restarts_retained(Stale::of(&stale)) {
            return Err(error);
        }
        self.refresh_column(name, node, Stale::of(&stale), height, stale.state_ready, false)?;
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
        let (tail, states) = staged.computed_tail(name, vr)?;
        self.inner.publish_computed(name, CachePublication::Rows {
            from: vr, tail: &tail, continues: false, states: CacheStates::Endpoints(states), anchors: Vec::new(), pending: None,
        })?;
        Ok(true)
    }

    /// Rows `[0, end)` staged and refreshed exactly, or `None` when that refresh fails.
    fn refresh_prefix(&mut self, name: &str, end: usize) -> Result<Option<DataFrame>> {
        #[cfg(test)]
        STAGED_PREFIXES.with(|count| count.set(count.get() + 1));
        let mut staged = self.inner.stage_prefix(name, end)?;
        let mut runtime = CacheRefresh { inner: &mut staged, window: self.window, observe: false };
        let stale = runtime.inner.shared_stale_computed_columns(Some(name)).next().expect("a staged prefix is stale");
        let node = stale.directive.downcast_ref::<Ast>().expect("cached directive is bound");
        let refreshed = runtime.refresh_column(name, node, Stale::of(&stale), end, stale.state_ready, true).is_ok();
        Ok(refreshed.then_some(staged))
    }

    /// Whether a finite window restarts at the retained rows: its stale cursor still
    /// refers to rows before them, whose outputs no visible or continued row reads.
    fn restarts_retained(&self, Stale { reach, vr, since, .. }: Stale) -> bool {
        self.window.is_some_and(|window| {
            let retained = window.retained_start;
            matches!(reach.history, volas_core::History::Window | volas_core::History::Accumulator)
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
        stale: Stale,
        height: usize,
        mut has_state: bool,
        exact: bool,
    ) -> Result<()> {
        let Stale { reach, vr, since, warm } = stale;
        let origin = self.inner.origin();
        if !exact && self.restarts_retained(stale) {
            let retained = self.window.expect("a retained restart has a window").retained_start;
            return self.refresh_retained_window(name, node, vr, retained, height);
        }
        let can_resume = warm && vr >= node.resume_inputs();
        let recovered = if can_resume && !has_state && vr > 0 && reach.history.recursive() {
            crate::replay::stage_states_at(self.inner, name, vr)?
        } else {
            None
        };
        has_state |= recovered.is_some();
        let lead = self.inner.lead_rows();
        let led = if since < origin && lead > 0 {
            let needed = if has_state && reach.history.recursive() { reach.resume } else { reach.lead() };
            let rows = if reach.history.recursive() && !has_state && since + lead >= origin {
                origin - since
            } else {
                needed.saturating_sub(vr).min(origin - since)
            };
            (rows > 0).then(|| self.inner.led(self.inner, rows)).transpose()?
        } else {
            None
        };
        let offset = led.as_ref().map_or(0, |df| df.height() - height);
        let pending = if led.is_none() { self.pending_row(name, node, reach, vr) } else { None };
        if warm && vr + offset >= node.resume_inputs() && has_state {
            // One resident row can publish directly through the core scalar write.
            // A recovered slice or a pending checkpoint needs staged publication.
            let step = if recovered.is_none() && height - vr == 1 && pending.is_none() {
                advance_cached_with(self.inner, name, node, (vr + offset, since), led.as_ref(), None)?
            } else {
                StepOutcome::NotApplicable
            };
            let replay_only = match step {
                StepOutcome::Stepped(_) => return Ok(()),
                StepOutcome::Declined => true,
                StepOutcome::NotApplicable => false,
            };
            let input = led.as_ref().unwrap_or(self.inner);
            let (prior, anchors) = match recovered {
                Some(((words, _), anchors)) => (Some(StateBuffer::try_from(words)?), anchors),
                None => (self.inner.computed_resume_buffer(name).cloned(), Vec::new()),
            };
            if let Some(prior) = prior {
                let rows = vr + offset..height + offset;
                let resident = StateBuffer::resident_bytes([Some(&prior), self.inner.computed_resume_buffer(name)])
                    + self.inner.computed_resume_resident(name);
                let mark = pending.map(|row| row + 1 - input.origin());
                let span = ResumeSpan { rows, since, mark, resident, replay_only };
                let dtype = self.inner.column(name)?.dtype();
                if let Some(prepared) = prepare_resume(
                    input, node, &prior, span, dtype, crate::exec::uses_resume_cache(node), &mut MemoryBudget::host_default(),
                )? {
                    return self.publish_tail(name, vr, &prepared.output, prepared.states, anchors, prepared.pending);
                }
            }
        }
        let stale = Stale { reach, vr, since, warm };
        if let Some(led) = led {
            return self.refresh_led(name, node, &led, stale, height);
        }
        self.recompute_stale(name, node, stale, height)
    }

    fn publish_tail(
        &mut self, name: &str, from: usize, tail: &Column,
        states: [Option<StateBuffer>; 2], anchors: Vec<Checkpoint>, pending: Option<Option<CheckpointRef>>,
    ) -> Result<()> {
        self.inner.publish_computed(name, CachePublication::Rows {
            from, tail, continues: false, states: CacheStates::Endpoints(states), anchors, pending,
        })
    }

    fn refresh_retained_window(&mut self, name: &str, node: &Ast, vr: usize, start: usize, height: usize) -> Result<()> {
        let resident = self.inner.computed_state_bytes(name);
        let retained = (start > 0).then(|| self.inner.slice_data_for_execution(start, height, None, resident))
            .transpose()?;
        let (input, bytes) = retained.as_ref().map_or((&*self.inner, 0), |(input, bytes)| (input, *bytes));
        work(input.height());
        let (mut values, state, before, _) = crate::exec::execute_for_live_cache(input, node, resident.saturating_add(bytes))?;
        drop(retained);
        if vr < start {
            let endpoints: u128 = [&state, &before].into_iter().flatten().map(|state| state.allocated_bytes()).sum();
            values = values.prepend_missing(start - vr, resident.saturating_add(endpoints))?;
        } else {
            values = values.slice(vr - start, values.len())?;
        }
        // The column's history and its first output stay: a restart at the retained
        // rows only leaves the rows before them without values.
        self.inner.publish_computed(name, CachePublication::Rows {
            from: vr, tail: &values, continues: true, states: CacheStates::Endpoints([state, before]), anchors: Vec::new(), pending: None,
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
        Stale { reach, vr, since, warm }: Stale,
        height: usize,
    ) -> Result<()> {
        let origin = self.inner.origin();
        let held = since >= origin;
        let lb = reach.lookback;
        let df = &*self.inner;
        // A directive with no recursion and no position output anywhere (SMA, ROC,
        // `close > ma:20`, price transforms, CDL, …) depends only on a fixed trailing
        // window, so recomputing a window is exact and O(lookback): the window reaches
        // `lb + 1` rows behind the first stale row (one more than the lookback covers
        // indicators that emit from a partial first difference) and doubles that as
        // margin. The decision is structural (`evaluates_on_a_window`, the rule a resume
        // reads its operands by), never inferred from the values. It carries no state.
        let win = crate::lookback::warm_span(lb);
        if vr > win && crate::lookback::evaluates_on_a_window(node) {
            let start = vr - win;
            work(height - start);
            // `slice_data` skips the per-cached-column ComputedMeta clone; the window is
            // read-only and discarded.
            let windowed =
                crate::execute(&df.slice_data(start, height)?, node)?;
            let tail = windowed.slice(vr - start, windowed.len())?;
            return self.inner.publish_computed(name, CachePublication::Rows {
                from: vr, tail: &tail, continues: false, states: CacheStates::Unchanged, anchors: Vec::new(), pending: None,
            });
        }
        if reach.history.recursive() && !held {
            // The rows the recursion started on are gone: replay its checkpoint.
            // Replay may pass rows before the stale tail.
            let pending = self.pending_row(name, node, reach, 0);
            return self.replay_column(name, node, (vr, height, since), pending, &mut MemoryBudget::host_default());
        }
        // Cold / warm-up / no resume: recompute the column and capture both states.
        // Inside warm-up (`vr < lb`) the whole column is rewritten, re-applying the
        // full-series warm-up mask to the early rows, so they are frozen correctly when
        // the resume takes over at the warm boundary; past it only the stale tail is
        // (the rows before are exact — and a head-dropped slice's carried head is not
        // reproducible from its own rows).
        work(df.height());
        let (recomputed, state, before, anchors) =
            crate::exec::execute_for_live_cache(df, node, df.computed_state_bytes(name))?;
        let from = if warm { vr } else { 0 };
        let tail = recomputed.slice(from, recomputed.len())?;
        let anchors = if since == origin { anchors } else { Vec::new() };
        self.publish_tail(name, from, &tail, [state, before], anchors, None)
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
        led: &DataFrame,
        Stale {
            reach,
            vr,
            since,
            warm,
        }: Stale,
        height: usize,
    ) -> Result<()> {
        let off = led.height() - height;
        if reach.history.recursive() && since < led.origin() {
            return self.replay_column(name, node, (vr, height, since), None, &mut MemoryBudget::host_default());
        }
        work(led.height());
        let (recomputed, state, before, anchors) =
            crate::exec::execute_for_live_cache(led, node, self.inner.computed_state_bytes(name))?;
        let from = if warm { vr } else { 0 };
        let tail = recomputed.slice(off + from, recomputed.len())?;
        let anchors = if since == led.origin() { anchors } else { Vec::new() };
        self.inner.publish_computed(name, CachePublication::Rows {
            from, tail: &tail, continues: true, states: CacheStates::Endpoints([state, before]), anchors, pending: None,
        })
    }

    /// The absolute row whose checkpoint the next drop of a bounded frame's head keeps for
    /// cached recursion `name`, when it is not kept yet: the drop keeps the
    /// frame's last `capacity` rows of twice that, so its head is `capacity` rows on.
    fn pending_row(&self, name: &str, node: &Ast, reach: volas_core::Reach, from: usize) -> Option<usize> {
        let w = self.window.as_ref().filter(|_| reach.history.recursive())?;
        // Compare frame-relative rows first: an ordinary append is already past
        // this boundary and needs neither absolute-coordinate sums nor an owner read.
        let row = w.capacity - 1 + reach.resume;
        if row < from || row >= self.inner.height() {
            return None;
        }
        if crate::exec::requires_prefix_checkpoint(node) {
            return None;
        }
        let at = self.inner.origin() + row;
        (!self.inner.has_computed_pending(name, at)).then_some(at)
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
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let mut budget = budget.scope();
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
        let lead = base.lead_rows();
        let mut plan = MaterializationPlan::new("checkpoint replay publication", height.saturating_add(lead));
        let owner = AdmittedWorkspace::owner_bytes();
        let slot = plan.push_workspace(0, owner);
        let (plan, workspace) = plan.admit_with_conditional_workspace(&mut budget, slot)?;
        plan.finish();
        let led = (lead > 0).then(|| volas_core::dataframe::lead_frame_in(base, lead, &workspace, owner)).transpose()?;
        let led_bytes = led.as_ref().map_or(0, |frame| {
            volas_core::dataframe::lead_frame_metadata_bytes(frame.width())
                + frame.columns().iter().map(Column::storage_bytes).sum::<u128>()
        });
        let df = led.as_ref().unwrap_or(base);
        let off = df.height() - height;
        work(df.height());
        workspace.check(df.height(), owner + led_bytes)?;
        let frame = Frame::from(df).with_storage(Some(&workspace)).with_resident(owner + led_bytes);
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
        let origin = self.inner.origin();
        let vouched = vr.max(self.window.map_or(0, |w| w.visible_start));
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
                let (point, anchors) = crate::replay::stage_checkpoint_at_in(base, name, frame, at)?.ok_or_else(fail)?;
                (Cow::Owned(point), anchors)
            }
        };
        // the frame's first row the replay writes (the rows before it keep their values)
        let from = (checkpoint.at + 1).checked_sub(origin).ok_or_else(fail)?;
        let anchor_resident = anchors_bytes(&anchors, anchors.capacity());
        let boundary_resident = checkpoint_bytes(checkpoint.as_ref());
        let frame = frame.with_resident(anchor_resident + boundary_resident);
        let deferred = crate::exec::requires_prefix_checkpoint(node);
        if deferred || checkpoint.state.is_none() {
            let (tail, after, before, kept) = if deferred {
                let (tail, after, before) =
                    history::replay_live_in(frame, node, &checkpoint, df.height(), since)?.ok_or_else(fail)?;
                (tail, after, before, None)
            } else {
                history::replay_raw_in(frame, node, &checkpoint, pending)?.ok_or_else(fail)?
            };
            let frame = frame.with_resident(tail.storage_bytes() + kept.as_ref().map_or(0, checkpoint_bytes));
            let before_bytes = before.as_ref().map_or(0, Vec::capacity) as u128 * 8;
            let after = after.map(|words| history::freeze(frame.with_resident(before_bytes), words)).transpose()?;
            let after_bytes = after.as_ref().map_or(0, |words| size_of_val(&**words) as u128 + volas_core::StateWords::OWNED_HEADER_BYTES);
            let before = before.map(|words| history::freeze(frame.with_resident(after_bytes), words)).transpose()?;
            drop((led, checkpoint, workspace));
            let mut publication = budget.scope();
            let raw_resident = kept.as_ref().map_or(0, |point| point.raw.iter().map(|(_, col)| col.storage_bytes()).sum());
            publication.charge_persistent(tail.len(), raw_resident, "staged replay checkpoints")?;
            self.inner.publish_computed(name, CachePublication::Rows {
                from, tail: &tail, continues: true,
                states: CacheStates::Replay { states: [after.as_ref(), before.as_ref()], pending: kept.as_ref(), budget: &mut publication },
                anchors, pending: None,
            })?;
            return Ok(());
        }
        // the replay's stops, in `df`'s rows: the pending row's, the row before the last, the last
        let stop = pending
            .and_then(|p| p.checked_sub(df.origin()))
            .filter(|&t| t >= from + off && t + 2 < df.height());
        let mut tail: Option<volas_core::Column> = None;
        let mut points = [None, None, None];
        let ends = [stop.map(|t| t + 1), Some(df.height() - 1), Some(df.height())];
        for (slot, end) in ends.into_iter().enumerate().filter_map(|(slot, end)| Some((slot, end?))) {
            let at = points[..slot].iter().rev().flatten().next().unwrap_or(checkpoint.as_ref());
            let resident = tail.as_ref().map_or(0, Column::storage_bytes)
                + points.iter().flatten().map(checkpoint_bytes).sum::<u128>();
            let (part, next) =
                history::replay_in(frame.with_resident(resident), node, at, end, since)?
                    .ok_or_else(fail)?;
            if !part.is_empty() {
                match &mut tail {
                    Some(tail) => {
                        let rows = tail.len() + part.len();
                        frame.with_resident(resident).storage().expect("checkpoint replay workspace")
                            .check(rows, checkpoint_bytes(&next) + part.storage_bytes() + 2 * rows as u128 * size_of::<f64>() as u128)?;
                        tail.append(&part)?;
                    }
                    None => tail = Some(part),
                }
            }
            points[slot] = Some(next);
        }
        let kept = pending.and_then(|p| points.iter().flatten().find(|cp| cp.at == p));
        let [_, before, last] = &points;
        let states = [last, before].map(|point| point.as_ref().and_then(|point| point.state.as_ref()));
        let tail = tail.expect("a replay advances rows");
        drop((led, checkpoint, workspace));
        let mut publication = budget.scope();
        self.inner.publish_computed(name, CachePublication::Rows {
            from, tail: &tail, continues: true, states: CacheStates::Replay { states, pending: kept, budget: &mut publication }, anchors, pending: None,
        })?;
        Ok(())
    }
}

struct ResumeSpan {
    rows: std::ops::Range<usize>,
    since: usize,
    mark: Option<usize>,
    resident: u128,
    replay_only: bool,
}

struct PreparedResume {
    output: Column,
    states: [Option<StateBuffer>; 2],
    pending: Option<Option<CheckpointRef>>,
}

fn stage_words(
    current: &mut Vec<f64>, candidate: &mut Vec<f64>, before: &mut Option<()>,
    step: impl FnOnce(&[f64], &mut [f64]) -> Result<Option<f64>>,
) -> Result<Option<f64>> {
    *before = None;
    let Some(value) = step(current, candidate)? else { return Ok(None); };
    std::mem::swap(current, candidate);
    *before = Some(());
    Ok(Some(value))
}

#[cold]
#[inline(never)]
fn prepare_resume(
    input: &DataFrame, node: &Ast, prior: &StateBuffer, span: ResumeSpan, dtype: DType, live: bool,
    budget: &mut MemoryBudget,
) -> Result<Option<PreparedResume>> {
    let ResumeSpan { rows, since, mark, resident, replay_only } = span;
    work(rows.len());
    let whole = since >= input.origin();
    if live && !replay_only {
        if let Some(done) = resume_cache(input, node, prior, rows.clone(), since, mark, resident - prior.allocated_bytes())? {
            let pending = mark.map(|end| checkpoint(input, node, done.marked, end, whole)
                .and_then(|point| point.map(CheckpointRef::try_from).transpose())).transpose()?;
            return Ok(Some(PreparedResume {
                output: done.output,
                states: [Some(done.final_state), Some(done.before_last)],
                pending,
            }));
        }
    }

    let mut budget = budget.scope();
    let snapshot = prior.snapshot(resident.saturating_sub(prior.allocated_bytes()), &mut budget)?;
    let mut plan = MaterializationPlan::new("cache refresh", rows.len());
    let slot = plan.push_workspace(0, resident + (rows.len() as u128 + 2 * snapshot.len() as u128) * 8);
    let (admitted, storage) = plan.admit_with_conditional_workspace(&mut budget, slot)?;
    admitted.finish();
    if replay_only {
        debug_assert_eq!(rows.len(), 1);
        debug_assert!(mark.is_none());
        let saved = size_of_val(snapshot.as_ref()) as u128;
        // The vector engine accounts for its borrowed input state.
        let overlap = if prior.words().is_some() { saved } else { 0 };
        let frame = Frame::from(input).with_storage(Some(&storage)).with_resident(resident - overlap);
        let Some((output, after)) = crate::exec_resume::resume::resume_for(
            frame, node, &snapshot, rows, since, crate::exec_resume::prefix::Use::Preserve,
        )? else { return Ok(None); };
        let resident = resident + output.storage_bytes();
        let states = if live {
            let mut before = storage.alloc_vec(snapshot.len(), resident + size_of_val(after.as_slice()) as u128 + saved - overlap)?;
            before.extend_from_slice(&snapshot);
            drop(snapshot);
            crate::exec::resumed_endpoints(node, after, before, resident)?
        } else {
            drop(snapshot);
            let [after, _] = StateBuffer::word_pair_in_budget([Some(after), None], resident, &mut budget)?;
            [after, Some(prior.clone())]
        };
        budget.commit();
        return Ok(Some(PreparedResume { output, states, pending: None }));
    }
    let mut values = storage.alloc_vec(rows.len(), resident)?;
    let mut state = storage.alloc_vec(snapshot.len(), resident + values.capacity() as u128 * 8)?;
    state.extend_from_slice(&snapshot);
    let mut candidate = storage.alloc_vec(snapshot.len(), resident + (values.capacity() + state.capacity()) as u128 * 8)?;
    candidate.resize(snapshot.len(), 0.0);
    let mut pending = None;
    let mut from = rows.start;
    let mut before = None;
    while from < rows.end {
        let live = resident + (values.capacity() + state.capacity() + candidate.capacity()) as u128 * 8;
        let Some(value) = stage_words(&mut state, &mut candidate, &mut before, |current, next| {
            scalar::step_prepared(input, node, current, (from, since), next, Some(&storage), live)
        })?
        else { break };
        values.push(value);
        from += 1;
        if mark == Some(from) {
            pending = Some(checkpoint_from_words(input, node, &state, from, whole, &storage, live)?);
        }
    }
    let mut before = before.map(|()| candidate);
    let mut output = scalar_output(dtype, values)?;
    let stops = [mark.filter(|&end| end < rows.end - 1), Some(rows.end - 1), Some(rows.end)];
    for end in stops.into_iter().flatten() {
        if end <= from { continue; }
        let live = resident + output.storage_bytes() + before.as_ref().map_or(0, |words| words.capacity() as u128 * 8);
        let frame = Frame::from(input).with_storage(Some(&storage)).with_resident(live);
        let Some((tail, next)) = crate::exec_resume::resume::resume_for(frame, node, &state, from..end, since, crate::exec_resume::prefix::Use::Preserve)?
        else { return Ok(None); };
        if output.is_empty() {
            output = tail;
        } else {
            output.append(&tail)?;
        }
        before = Some(std::mem::replace(&mut state, next));
        from = end;
        if mark == Some(from) {
            pending = Some(checkpoint_from_words(input, node, &state, from, whole, &storage, live)?);
        }
    }
    let Some(before) = before else { return Ok(None); };
    drop(snapshot);
    let resident = resident + output.storage_bytes();
    let states = if live {
        crate::exec::resumed_endpoints(node, state, before, resident)?
    } else {
        StateBuffer::word_pair_in_budget([Some(state), Some(before)], resident, &mut budget)?
    };
    budget.commit();
    Ok(Some(PreparedResume { output, states, pending }))
}

fn checkpoint_from_words(
    df: &DataFrame, node: &Ast, state: &[f64], end: usize, whole: bool,
    workspace: &AdmittedWorkspace, resident: u128,
) -> Result<Option<CheckpointRef>> {
    workspace.check(state.len(), resident + size_of_val(state) as u128
        + volas_core::StateWords::OWNED_HEADER_BYTES + CheckpointRef::HEADER_BYTES as u128)?;
    let mut words = workspace.alloc_vec(state.len(), resident)?;
    words.extend_from_slice(state);
    checkpoint(df, node, Some(words), end, whole)?.map(CheckpointRef::try_from).transpose()
}

fn scalar_output(dtype: DType, words: Vec<f64>) -> Result<Column> {
    if dtype == DType::Bool {
        let mut values = volas_core::reserve_rows(words.len(), "cache boolean values")?;
        values.extend(words.iter().map(|value| *value != 0.0));
        let validity = Validity::from_valid_iter(words.len(), words.iter().map(|value| !value.is_nan()))?;
        return Column::bool_with(values, validity);
    }
    Ok(Column::f64(words))
}

/// Replay and publish a cache tail with an explicit publication budget.
#[doc(hidden)]
pub fn replay_cached(
    frame: &mut DataFrame,
    name: &str,
    node: &Ast,
    range: (usize, usize, usize),
    pending: Option<usize>,
    budget: &mut MemoryBudget,
) -> Result<()> {
    CacheRefresh { inner: frame, window: None, observe: false }.replay_column(name, node, range, pending, budget)
}

#[cfg(test)]
mod work_tests {
    use super::*;

    #[test]
    fn a_partial_candidate_never_becomes_a_before_endpoint() {
        let mut current = vec![-0.0, 7.0];
        let mut candidate = vec![5.0, 6.0];
        let mut before = Some(());
        let result = stage_words(&mut current, &mut candidate, &mut before, |_, candidate| {
            candidate[0] = 42.0;
            Ok(None)
        });
        assert_eq!(result.unwrap(), None);
        assert!(before.is_none());
        assert_eq!(current[0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(current[1].to_bits(), 7.0f64.to_bits());
        assert_eq!(candidate[0].to_bits(), 42.0f64.to_bits());
        let retry = stage_words(&mut current, &mut candidate, &mut before, |current, candidate| {
            candidate.copy_from_slice(current);
            candidate[1] = 9.0;
            Ok(Some(9.0))
        }).unwrap();
        assert_eq!(retry, Some(9.0));
        assert_eq!(before.map(|()| candidate[1].to_bits()), Some(7.0f64.to_bits()));
    }

    fn rows_after_appends(appends: usize) -> usize {
        let missing = || DataFrame::new(vec!["close".into()], vec![Column::f64(vec![f64::NAN])], None).unwrap();
        let mut frame = missing();
        let node = std::sync::Arc::new(crate::bind_frame(&crate::parse("ema:3").unwrap(), &|name| name == "close", "ema:3").unwrap());
        PreparedCache::prepare(&frame, &node, "ema:3", 0).unwrap().publish(&mut frame).unwrap();
        REFRESH_ROWS.with(|count| count.set(0));
        for _ in 0..appends {
            frame.append(&missing()).unwrap();
            assert!(observe_cold(&mut frame, None));
            assert!(!frame.has_stale_computed());
            assert_eq!(frame.computed_first_present("ema:3"), None);
        }
        REFRESH_ROWS.with(std::cell::Cell::get)
    }

    /// An ema:3 that never sees a close never seeds. Each append continues its unseeded
    /// state over the one new row: the work over `n` appends is linear in `n`, never a
    /// recompute from the first row per append.
    #[test]
    fn a_cold_recursion_continues_over_the_appended_rows_only() {
        let counts: Vec<usize> = [16, 32, 64, 128].map(rows_after_appends).to_vec();
        // The first append recomputes the two rows before the warm-up ends; then one row each.
        assert_eq!(counts, [17, 33, 65, 129]);
    }

    /// Staged prefix refreshes over `appends` appends to an ema:3 whose cursor row holds
    /// an int64 past 2^53, after `held` more rows.
    fn probes_while_failing_at_the_cursor(held: usize, appends: usize) -> usize {
        let ints = |values: Vec<i64>| DataFrame::new(vec!["close".into()], vec![Column::i64(values)], None).unwrap();
        let mut frame = ints(vec![10]);
        let node = std::sync::Arc::new(crate::bind_frame(&crate::parse("ema:3").unwrap(), &|name| name == "close", "ema:3").unwrap());
        PreparedCache::prepare(&frame, &node, "ema:3", 0).unwrap().publish(&mut frame).unwrap();
        frame.append(&ints(vec![(1 << 53) + 1])).unwrap();
        observe_cold(&mut frame, None);
        frame.append(&ints(vec![10; held])).unwrap();
        observe_cold(&mut frame, None);
        STAGED_PREFIXES.with(|count| count.set(0));
        for _ in 0..appends {
            frame.append(&ints(vec![10])).unwrap();
            assert!(!observe_cold(&mut frame, None));
            assert_eq!(frame.computed_first_present("ema:3"), None);
        }
        STAGED_PREFIXES.with(std::cell::Cell::get)
    }

    /// A cold column that fails at its cursor row probes forward from that row: one
    /// staged prefix per append, however many rows the frame holds after it.
    #[test]
    fn a_cold_column_failing_at_its_cursor_probes_once_per_append() {
        for held in [8, 256, 4096] {
            assert_eq!([1, 16, 64].map(|n| probes_while_failing_at_the_cursor(held, n)), [1, 16, 64], "held {held}");
        }
    }

    /// A batch whose int64 past 2^53 sits after rows that compute: the probes from the
    /// cursor grow until they pass the failing row, the last span is bisected, and the
    /// valid prefix is published with its first value.
    #[test]
    fn a_later_failure_publishes_the_prefix_found_by_growing_probes() {
        let ints = |values: Vec<i64>| DataFrame::new(vec!["close".into()], vec![Column::i64(values)], None).unwrap();
        let mut frame = ints(vec![10]);
        let node = std::sync::Arc::new(crate::bind_frame(&crate::parse("ema:3").unwrap(), &|name| name == "close", "ema:3").unwrap());
        PreparedCache::prepare(&frame, &node, "ema:3", 0).unwrap().publish(&mut frame).unwrap();
        let mut batch = vec![10; 12];
        batch[9] = (1 << 53) + 1;
        frame.append(&ints(batch)).unwrap();
        STAGED_PREFIXES.with(|count| count.set(0));
        assert!(observe_cold(&mut frame, None));
        // The failing input is frame row 10. Prefixes of 2, 4 and 8 rows refresh, the
        // probe of 12 fails, then the bisection tries 10 (refreshes) and 11 (fails): six.
        assert_eq!(STAGED_PREFIXES.with(std::cell::Cell::get), 6);
        let stale = frame.shared_stale_computed_columns(Some("ema:3")).next().unwrap();
        assert_eq!((stale.valid_rows, frame.computed_first_present("ema:3")), (10, Some(2)));
    }

    /// A warm column with more than one stale row resumes them in one block from its
    /// carried state, bit for bit as a full compute.
    #[test]
    fn a_warm_block_resumes_from_the_carried_state() {
        let closes = |values: Vec<f64>| DataFrame::new(vec!["close".into()], vec![Column::f64(values)], None).unwrap();
        let all: Vec<f64> = (0..12).map(|i| 100.0 + f64::from(i % 5)).collect();
        for text in ["ema:3", "rsi:3", "ema:3@(rsi:3)"] {
            let mut frame = closes(all[..9].to_vec());
            let node = std::sync::Arc::new(crate::bind_frame(&crate::parse(text).unwrap(), &|name| name == "close", text).unwrap());
            PreparedCache::prepare(&frame, &node, text, 0).unwrap().publish(&mut frame).unwrap();
            frame.append(&closes(all[9..].to_vec())).unwrap();
            REFRESH_ROWS.with(|count| count.set(0));
            let (published, result) = refresh_cached(&mut frame, Some(text), None);
            result.unwrap();
            assert!(published && !frame.has_stale_computed(), "{text}");
            assert_eq!(REFRESH_ROWS.with(std::cell::Cell::get), 3, "{text}: the three stale rows only");
            let expected = crate::execute(&closes(all.clone()), &node).unwrap().to_f64_vec().unwrap();
            let got = frame.column(text).unwrap().to_f64_vec().unwrap();
            assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{text}");
        }
    }

    /// A cold column whose history before the frame is lost never computes again: an
    /// append neither refreshes nor probes it, and its read still raises why.
    #[test]
    fn a_cold_column_with_a_lost_history_is_not_observed() {
        let missing = || DataFrame::new(vec!["close".into()], vec![Column::f64(vec![f64::NAN])], None).unwrap();
        let mut frame = missing();
        let node = std::sync::Arc::new(crate::bind_frame(&crate::parse("ema:3").unwrap(), &|name| name == "close", "ema:3").unwrap());
        PreparedCache::prepare(&frame, &node, "ema:3", 0).unwrap().publish(&mut frame).unwrap();
        let why = VolasError::Value("an input past 2^53".into());
        frame.set_computed_checkpoint("ema:3", Err(Some(why.clone()))).unwrap();
        REFRESH_ROWS.with(|count| count.set(0));
        STAGED_PREFIXES.with(|count| count.set(0));
        for _ in 0..8 {
            frame.append(&missing()).unwrap();
            assert!(!observe_cold(&mut frame, None));
        }
        assert!(frame.cold_stale_computed_names().is_empty());
        assert_eq!((REFRESH_ROWS.with(std::cell::Cell::get), STAGED_PREFIXES.with(std::cell::Cell::get)), (0, 0));
        assert_eq!(frame.computed_history_lost("ema:3"), Some(&why));
    }
}
