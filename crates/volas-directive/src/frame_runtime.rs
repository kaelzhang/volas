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
//! successful resume leaves both. A live smoothing or volatility session holds both in
//! one allocation: the earlier row is its last-row record. A new row resumes from the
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

use std::borrow::Cow;
use std::cell::RefCell;

use volas_core::{Checkpoint, CheckpointRef, Column, DataFrame, DType, MemoryBudget, Result, Validity, VolasError};
use volas_core::dataframe::StateBuffer;
use crate::exec::{checkpoint, execute_resume, resume_cache};
use crate::exec::{execute_resume_step, ResumeScratch};
use crate::types::Ast;

std::thread_local! {
    // One staging workspace per thread: a steady live refresh reuses it and allocates nothing.
    static RESUME_SCRATCH: RefCell<ResumeScratch> = RefCell::default();
}

fn step_row(df: &DataFrame, node: &Ast, prev: &[f64], position: (usize, usize), next: &mut [f64]) -> Option<f64> {
    // Refresh evaluates Rust operands only, with no callbacks into Python or another refresh.
    RESUME_SCRATCH.with_borrow_mut(|scratch| execute_resume_step(df, node, prev, position, next, scratch))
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
    /// Compute the values and history without touching the destination frame.
    pub fn prepare(input: &DataFrame, node: &std::sync::Arc<Ast>, name: &str, retained: usize) -> Result<Self> {
        let reach = crate::lookback::reach(node);
        let start = if reach.history == volas_core::History::Window { retained } else { 0 };
        let sliced = (start > 0).then(|| input.slice_data_for_execution(start, input.height(), None, 0)).transpose()?;
        let (input, resident) = sliced.as_ref().map_or((input, 0), |(frame, bytes)| (frame, *bytes));
        let (mut values, state, before, anchors) = crate::exec::execute_for_live_cache(input, node, resident)?;
        drop(sliced);
        if start > 0 {
            let resident = StateBuffer::resident_bytes([state.as_ref(), before.as_ref()]);
            values = values.prepend_missing(start, resident)?;
        }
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
        frame.install_computed_result(&name, values, directive, reach, states, anchors)?;
        Ok(name)
    }
}

/// Row bounds of the frame's retained window, when it has one.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct CacheWindow {
    pub retained_start: usize,
    pub visible_start: usize,
    pub capacity: usize,
}

/// Refresh each requested stale column. Report whether any column was published,
/// including when a later column returns an error.
pub fn refresh_cached(
    frame: &mut DataFrame, only: Option<&str>, window: Option<CacheWindow>,
) -> (bool, Result<()>) {
    let mut runtime = CacheRefresh { inner: frame, window };
    let mut published = false;
    let result = runtime.refresh(only, &mut published);
    (published, result)
}

struct CacheRefresh<'a> {
    inner: &'a mut DataFrame,
    window: Option<CacheWindow>,
}

impl CacheRefresh<'_> {
    fn refresh(&mut self, only: Option<&str>, published: &mut bool) -> Result<()> {
        let height = self.inner.height();
        for stale in self.inner.shared_stale_computed_columns(only) {
            let volas_core::StaleComputed {
                name,
                directive,
                reach,
                valid_rows: vr,
                since,
                warm,
                state_ready,
            } = stale;
            let node = directive.downcast_ref::<Ast>().expect("cached directive is bound");
            self.refresh_column(
                &name, node, Stale { reach, vr, since, warm }, height, state_ready,
            )?;
            *published = true;
        }
        Ok(())
    }

    /// Refresh one cached column whose rows `[vr, height)` are stale, continuing its
    /// bound directive `node` over the live frame.
    fn refresh_column(
        &mut self,
        name: &str,
        node: &Ast,
        Stale {
            reach,
            vr,
            since,
            warm,
        }: Stale,
        height: usize,
        mut has_state: bool,
    ) -> Result<()> {
        let origin = self.inner.origin();
        if let Some(window) = self.window {
            let retained = window.retained_start;
            if matches!(reach.history, volas_core::History::Window | volas_core::History::Accumulator)
                && since < origin + retained && vr < retained.saturating_add(reach.lead())
            {
                return self.refresh_retained_window(name, node, vr, retained, height);
            }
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
            let live = crate::exec::uses_resume_cache(node);
            // One resident row can publish directly through the core scalar write.
            // A recovered slice or a pending checkpoint needs staged publication.
            if recovered.is_none() && height - vr == 1 && pending.is_none()
                && self.resume_cached_or_step(name, node, (vr + offset, since), led.as_ref(), live)?.is_some()
            {
                return Ok(());
            }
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
                let span = ResumeSpan { rows, since, mark, resident };
                let dtype = self.inner.column(name)?.dtype();
                if let Some(prepared) = prepare_resume(input, node, &prior, span, dtype, live)? {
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
        self.inner.publish_computed_tail(name, from, tail, states, anchors, pending)
    }

    fn refresh_retained_window(&mut self, name: &str, node: &Ast, vr: usize, start: usize, height: usize) -> Result<()> {
        let resident = self.inner.computed_state_bytes(name);
        let retained = (start > 0).then(|| self.inner.slice_data_for_execution(start, height, None, resident))
            .transpose()?;
        let (input, bytes) = retained.as_ref().map_or((&*self.inner, 0), |(input, bytes)| (input, *bytes));
        let (mut values, state, before, _) = crate::exec::execute_for_live_cache(input, node, resident.saturating_add(bytes))?;
        drop(retained);
        if vr < start {
            let endpoints: u128 = [&state, &before].into_iter().flatten().map(|state| state.allocated_bytes()).sum();
            values = values.prepend_missing(start - vr, resident.saturating_add(endpoints))?;
        } else {
            values = values.slice(vr - start, values.len())?;
        }
        self.publish_tail(name, vr, &values, [state, before], Vec::new(), None)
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
            // `slice_data` skips the per-cached-column ComputedMeta clone; the window is
            // read-only and discarded.
            let windowed =
                crate::execute(&df.slice_data(start, height)?, node)?;
            let tail = windowed.slice(vr - start, windowed.len())?;
            self.inner
                .update_computed_tail(name, vr, &tail)?;
            return Ok(());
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
        let (recomputed, state, before, anchors) =
            crate::exec::execute_for_live_cache(led, node, self.inner.computed_state_bytes(name))?;
        let from = if warm { vr } else { 0 };
        let tail = recomputed.slice(off + from, recomputed.len())?;
        let anchors = if since == led.origin() { anchors } else { Vec::new() };
        self.inner.update_computed_anchors_with(name, anchors, |frame| {
            frame.continue_computed_buffers(name, from, &tail, state, before)
        })?;
        Ok(())
    }

    fn resume_cached_or_step(
        &mut self,
        name: &str,
        node: &Ast,
        position: (usize, usize),
        led: Option<&DataFrame>,
        live_recurrence: bool,
    ) -> Result<Option<f64>> {
        if live_recurrence {
            let value = crate::exec::advance_cached_session(self.inner, led, name, node, position)?;
            if value.is_some() {
                return Ok(value);
            }
        }
        self.inner.resume_computed_value(name, |live, prev, _, next| {
            step_row(led.unwrap_or(live), node, prev, position, next)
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
        let led = (self.inner.lead_rows() > 0)
            .then(|| self.inner.led(base, self.inner.lead_rows()))
            .transpose()?;
        let df = led.as_ref().unwrap_or(base);
        let off = df.height() - height;
        // an input the directive cannot read (an int64 past 2^53) is its own error — in the
        // rows the frame holds, or in those dropped without a checkpoint
        let fail = || match self.inner.computed_history_lost(name) {
            Some(e) => e.clone(),
            None => match crate::execute(df, node) {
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
                let (point, anchors) = crate::stage_checkpoint_at(&*self.inner, name, origin - 1)?.ok_or_else(fail)?;
                (Cow::Owned(point), anchors)
            }
        };
        // the frame's first row the replay writes (the rows before it keep their values)
        let from = (checkpoint.at + 1).checked_sub(origin).ok_or_else(fail)?;
        if crate::exec::requires_prefix_checkpoint(node) {
            let (tail, after, before) =
                crate::exec::replay_live(df, node, &checkpoint, df.height(), since)?
                    .ok_or_else(fail)?;
            return self.inner.update_computed_anchors_with(name, anchors, |frame| {
                frame.continue_computed(name, from, &tail, after, before)
            });
        }
        if checkpoint.state.is_none() {
            let (tail, last, before, kept) =
                crate::exec::replay_raw(df, node, &checkpoint, pending)?
                    .ok_or_else(fail)?;
            let kept = kept.map(volas_core::CheckpointRef::try_from).transpose()?;
            return self.inner.update_computed_anchors_with(name, anchors, |frame| {
                frame.continue_computed(name, from, &tail, last, before)?;
                if kept.is_some() { frame.set_computed_pending_ref(name, kept); }
                Ok(())
            });
        }
        // the replay's stops, in `df`'s rows: the pending row's, the row before the last, the last
        let stop = pending
            .and_then(|p| p.checked_sub(df.origin()))
            .filter(|&t| t >= from + off && t + 2 < df.height());
        let mut tail: Option<volas_core::Column> = None;
        let mut points = [None, None, None];
        let ends = [stop.map(|t| t + 1), Some(df.height() - 1), Some(df.height())];
        for (slot, end) in ends.into_iter().enumerate().filter_map(|(slot, end)| Some((slot, end?))) {
            let at = slot.checked_sub(1).and_then(|prev| points[prev].as_ref()).unwrap_or(checkpoint.as_ref());
            let (part, next) =
                crate::exec::replay(df, node, at, end, since)?
                    .ok_or_else(fail)?;
            if !part.is_empty() {
                match &mut tail {
                    Some(tail) => tail.append(&part)?,
                    None => tail = Some(part),
                }
            }
            points[slot] = Some(next);
        }
        let kept = pending.and_then(|p| points.iter().flatten().find(|cp| cp.at == p));
        let [_, before, last] = &points;
        let states = [last, before].map(|point| point.as_ref().and_then(|point| point.state.as_ref()));
        let tail = tail.expect("a replay advances rows");
        self.inner.update_computed_anchors_with(name, anchors, |frame| {
            frame.continue_computed_replay(name, from, &tail, states, kept, budget)
        })
    }
}

struct ResumeSpan {
    rows: std::ops::Range<usize>,
    since: usize,
    mark: Option<usize>,
    resident: u128,
}

struct PreparedResume {
    output: Column,
    states: [Option<StateBuffer>; 2],
    pending: Option<Option<CheckpointRef>>,
}

#[cold]
#[inline(never)]
fn prepare_resume(
    input: &DataFrame, node: &Ast, prior: &StateBuffer, span: ResumeSpan, dtype: DType, live: bool,
) -> Result<Option<PreparedResume>> {
    let ResumeSpan { rows, since, mark, resident } = span;
    let whole = since >= input.origin();
    if live {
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

    let mut budget = MemoryBudget::host_default();
    let snapshot = prior.snapshot(resident - prior.allocated_bytes(), &mut budget)?;
    let mut plan = volas_core::MaterializationPlan::new("cache refresh", rows.len());
    let slot = plan.push_workspace(0, resident + (rows.len() as u128 + 3 * snapshot.len() as u128) * 8);
    let mut admitted = plan.admit(&mut budget)?;
    let storage = admitted.workspace(slot)?;
    admitted.finish();
    let mut values = storage.alloc_vec(rows.len(), resident)?;
    let mut state = storage.alloc_vec(snapshot.len(), resident + values.capacity() as u128 * 8)?;
    state.extend_from_slice(&snapshot);
    let mut before = storage.alloc_vec(snapshot.len(), resident + (values.capacity() + state.capacity()) as u128 * 8)?;
    before.resize(snapshot.len(), 0.0);
    let mut pending = None;
    let mut from = rows.start;
    while from < rows.end {
        let Some(value) = step_row(input, node, &state, (from, since), &mut before) else { break };
        values.push(value);
        std::mem::swap(&mut state, &mut before);
        from += 1;
        if mark == Some(from) {
            pending = Some(checkpoint_from_words(input, node, &state, from, whole)?);
        }
    }

    let mut output = scalar_output(dtype, values)?;
    // The same word continuation is used if a scalar step declines. Neither the
    // successful scalar prefix nor a captured boundary is visible at this point.
    let stops = [mark.filter(|&end| end < rows.end - 1), Some(rows.end - 1), Some(rows.end)];
    for end in stops.into_iter().flatten() {
        if end <= from { continue; }
        let Some((tail, next)) = execute_resume(input, node, &state, from, end, since)? else { return Ok(None); };
        if output.is_empty() {
            output = tail;
        } else {
            output.append(&tail)?;
        }
        before = std::mem::replace(&mut state, next);
        from = end;
        if mark == Some(from) {
            pending = Some(checkpoint_from_words(input, node, &state, from, whole)?);
        }
    }
    let states = StateBuffer::word_pair([Some(state), Some(before)], resident + output.storage_bytes())?;
    Ok(Some(PreparedResume { output, states, pending }))
}

fn checkpoint_from_words(
    df: &DataFrame, node: &Ast, state: &[f64], end: usize, whole: bool,
) -> Result<Option<CheckpointRef>> {
    let mut words = volas_core::reserve_rows(state.len(), "pending checkpoint state")?;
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
    CacheRefresh { inner: frame, window: None }.replay_column(name, node, range, pending, budget)
}
