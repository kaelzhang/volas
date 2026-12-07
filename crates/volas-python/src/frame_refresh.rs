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
//! successful resume leaves both. A new row resumes from the first in one step; a
//! replaced last row first drops back to the second
//! (`DataFrame::invalidate_computed_forming_row`) and resumes from it — so a refresh
//! never re-steps or recomputes the rows before the stale ones. A recursion whose
//! history starts before the frame's row 0 (a bounded window dropped its head) is
//! recomputed only by replaying its checkpoint (`volas_core::Checkpoint`); without one
//! a recompute raises rather than restart the recursion on the rows the frame holds.

use std::borrow::Cow;
use std::cell::RefCell;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use volas_core::DataFrame;
use volas_directive::exec::{execute_resume_step, ResumeScratch};
use volas_directive::types::Ast;

#[allow(unused_imports)]
use crate::*;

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

impl PyDataFrame {
    /// The frame a NEW directive binds and computes over (`df[d]`, `exec`): the data
    /// columns only, so a name never reads a cached column — whose rows may be a stale
    /// placeholder — and is never resolved differently from a later refresh. Borrowed
    /// when the frame caches nothing.
    pub(crate) fn binding_frame(&self) -> PyResult<Cow<'_, DataFrame>> {
        self.frame_without(|n| self.inner.is_computed(n))
    }

    /// This frame without the columns `drop` names (borrowed when it names none).
    fn frame_without(&self, drop: impl Fn(&str) -> bool) -> PyResult<Cow<'_, DataFrame>> {
        if !self.inner.names().iter().any(|n| drop(n)) {
            return Ok(Cow::Borrowed(&self.inner));
        }
        let kept: Vec<String> = self
            .inner
            .names()
            .iter()
            .filter(|n| !drop(n))
            .cloned()
            .collect();
        Ok(Cow::Owned(self.inner.select(&kept).map_err(pyerr)?))
    }

    /// Recompute the stale tail of cached directive columns in place — all of
    /// them if `only` is `None`, else just the named one. O(new rows) per recursive
    /// column, O(lookback) per finite-window one.
    pub(crate) fn refresh_computed(&mut self, only: Option<&str>) -> PyResult<()> {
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
            // A refresh can update continuation state before a later step fails.
            self.record_write();
            self.refresh_column(
                &name,
                bound_directive(&directive),
                Stale {
                    reach,
                    vr,
                    since,
                    warm,
                },
                height,
                state_ready,
            )?;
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
    ) -> PyResult<()> {
        let origin = self.inner.origin();
        if self.window.is_some()
            && matches!(reach.history, volas_core::History::Window | volas_core::History::Accumulator)
        {
            let retained = self.retained_start();
            if since < origin + retained && vr < retained.saturating_add(reach.lead()) {
                // The stale cursor still refers to rows before the retained margin.
                // Restart finite windows at that margin. Discarded rows cannot
                // poison any value the frame is still able to show or continue.
                return self.refresh_retained_window(name, node, vr, retained, height);
            }
        }
        // The snapshot already checked this cursor while borrowing its metadata.
        // Only a replay or step needs to borrow the state words again.
        let can_resume = warm && vr >= node.resume_inputs();
        let mut has_resume = can_resume && has_state;
        // A selection ending before its source's last row carries a recursion's states
        // lazily: those as of its last valid row are replayed here, the first time the
        // column continues, from the nearest point of its history it keeps.
        if !has_resume
            && can_resume
            && vr > 0
            && reach.history.recursive()
        {
            has_resume = self.restore_carried_state(name, vr)?;
            has_state |= has_resume;
        }
        // The rows before row `vr` that a resume or a recompute of it reads, when the frame
        // does not hold them: its lead keeps them (a contiguous selection keeps the data
        // rows its cached columns read before its row 0), including the seed prefix
        // when a recursive continuation has not yet formed a state.
        let lead = self.inner.lead_rows();
        if since < origin && lead > 0 {
            let stateless = reach.history.recursive() && !has_state;
            let needed = if has_state && reach.history.recursive() { reach.resume } else { reach.lead() };
            let rows = match stateless {
                true if since + lead >= origin => Some(origin - since),
                _ if vr < needed => Some(needed - vr),
                _ => None,
            };
            if let Some(rows) = rows {
                // Other cached columns may retain an older lead. This column's
                // computation starts at `since`; earlier rows must never warm it up.
                let led = self.inner.led(&self.inner, rows.min(origin - since)).map_err(pyerr)?;
                return self.refresh_led(
                    name,
                    node,
                    &led,
                    Stale {
                        reach,
                        vr,
                        since,
                        warm,
                    },
                    height,
                );
            }
        }
        // The frame holds the column's whole history (it starts at or after row 0).
        let held = since >= origin;
        // Past warm-up with a carried state, a column resumes. Warm-up is counted on the
        // column's processed history, not on this frame's row numbers (a tail slice's
        // replaced last row is still past it). The gate keeps the warm-up region on the
        // full recompute: an indicator whose warm-up mask is length-dependent would
        // otherwise freeze an incrementally carried early row that a full recompute
        // masks. A resume reads `resume` rows before the new one (its lookback, plus the
        // row its window drops or SAR's earlier bar): a frame holding fewer (a tail
        // slice) recomputes over its own rows instead (or replays, see below). A resume
        // that would read complete rows the frame dropped declines (`since`).
        if has_resume {
            // One row at a time through the allocation-free step: each row's value and
            // the state as of it; the last two states are kept. Passing the row the next
            // drop of a bounded frame's head keeps, it leaves the checkpoint there.
            let pending = self.pending_row(name, node, reach, vr);
            let live_recurrence = volas_directive::exec::uses_resume_cache(node);
            if live_recurrence && height - vr > 1
                && self.resume_cached(name, node, (vr, height, since, held), pending)?
            {
                return Ok(());
            }
            let mut row = vr;
            while row < height {
                let pending_here = pending == Some(origin + row);
                if live_recurrence && pending_here
                    && self.resume_cached(name, node, (row, row + 1, since, held), pending)?
                {
                    row += 1;
                    continue;
                }
                let value = if pending_here {
                    self.step_with_pending(name, node, row, since, held)?
                } else {
                    self.resume_cached_or_step(name, node, (row, since), None, live_recurrence)?
                };
                let Some(_) = value else { break };
                row += 1;
            }
            if row == height {
                return Ok(());
            }
            // No single-row step (or it declined): the `Vec` resume over the rows left.
            if self.resume_rows(name, node, (row, height, since, held), pending)? {
                return Ok(());
            }
        }
        self.recompute_stale(name, node, Stale { reach, vr, since, warm }, height)
    }

    fn refresh_retained_window(&mut self, name: &str, node: &Ast, vr: usize, start: usize, height: usize) -> PyResult<()> {
        let resident = self.inner.computed_state_bytes(name);
        let retained = (start > 0).then(|| self.inner.slice_data_for_execution(start, height, None, resident))
            .transpose().map_err(pyerr)?;
        let (input, bytes) = retained.as_ref().map_or((&self.inner, 0), |(input, bytes)| (input, *bytes));
        let (mut values, state, before, _) = volas_directive::exec::execute_for_live_cache(input, node, resident.saturating_add(bytes))
            .map_err(value_err)?;
        drop(retained);
        if vr < start {
            let endpoints: u128 = [&state, &before].into_iter().flatten().map(|state| state.allocated_bytes()).sum();
            values = values.prepend_missing(start - vr, resident.saturating_add(endpoints)).map_err(pyerr)?;
        } else {
            values = values.slice(vr - start, values.len()).map_err(pyerr)?;
        }
        self.inner.update_computed_tail(name, vr, &values).map_err(pyerr)?;
        self.inner.set_computed_buffers(name, state, before);
        Ok(())
    }

    // A lazy selection recovers its state once. Its replay buffers must not
    // enlarge the stack of every later scalar refresh.
    #[cold]
    #[inline(never)]
    fn restore_carried_state(&mut self, name: &str, end: usize) -> PyResult<bool> {
        let Some((state, before)) = volas_core::Replay::continuation(
            &volas_directive::Replayer, &self.inner, name, end,
        )
        .map_err(pyerr)? else { return Ok(false); };
        self.inner.set_computed_states(name, Some(state), before).map_err(pyerr)?;
        Ok(true)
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
    ) -> PyResult<()> {
        let origin = self.inner.origin();
        let held = since >= origin;
        let lb = reach.lookback;
        let df = &self.inner;
        // A directive with no recursion and no position output anywhere (SMA, ROC,
        // `close > ma:20`, price transforms, CDL, …) depends only on a fixed trailing
        // window, so recomputing a window is exact and O(lookback): the window reaches
        // `lb + 1` rows behind the first stale row (one more than the lookback covers
        // indicators that emit from a partial first difference) and doubles that as
        // margin. The decision is structural (`evaluates_on_a_window`, the rule a resume
        // reads its operands by), never inferred from the values. It carries no state.
        let win = volas_directive::lookback::warm_span(lb);
        if vr > win && volas_directive::lookback::evaluates_on_a_window(node) {
            let start = vr - win;
            // `slice_data` skips the per-cached-column ComputedMeta clone; the window is
            // read-only and discarded.
            let windowed =
                volas_directive::execute(&df.slice_data(start, height).map_err(pyerr)?, node).map_err(value_err)?;
            let tail = windowed.slice(vr - start, windowed.len()).map_err(pyerr)?;
            self.inner
                .update_computed_tail(name, vr, &tail)
                .map_err(pyerr)?;
            return Ok(());
        }
        if reach.history.recursive() && !held {
            // The rows the recursion started on are gone: replay its checkpoint.
            // Replay may pass rows before the stale tail.
            let pending = self.pending_row(name, node, reach, 0);
            return self.replay_column(name, node, (vr, height, since), pending, &mut volas_core::MemoryBudget::host_default());
        }
        // Cold / warm-up / no resume: recompute the column and capture both states.
        // Inside warm-up (`vr < lb`) the whole column is rewritten, re-applying the
        // full-series warm-up mask to the early rows, so they are frozen correctly when
        // the resume takes over at the warm boundary; past it only the stale tail is
        // (the rows before are exact — and a head-dropped slice's carried head is not
        // reproducible from its own rows).
        let (recomputed, state, before, anchors) =
            volas_directive::exec::execute_for_live_cache(df, node, df.computed_state_bytes(name)).map_err(value_err)?;
        let from = if warm { vr } else { 0 };
        let tail = recomputed.slice(from, recomputed.len()).map_err(pyerr)?;
        let anchors = if since == origin { anchors } else { Vec::new() };
        self.inner.update_computed_anchors_with(name, anchors, |frame| {
            frame.update_computed_tail(name, from, &tail)?;
            frame.set_computed_buffers(name, state, before);
            Ok(())
        }).map_err(pyerr)?;
        Ok(())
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
    ) -> PyResult<()> {
        let off = led.height() - height;
        let mut row = vr;
        if warm && vr + off >= node.resume_inputs() && self.inner.computed_resume_buffer(name).is_some() {
            let live_recurrence = volas_directive::exec::uses_resume_cache(node);
            while row < height {
                let value = self.resume_cached_or_step(name, node, (row + off, since), Some(led), live_recurrence)?;
                let Some(_) = value else { break };
                row += 1;
            }
            if row == height {
                return Ok(());
            }
            // No single-row step (or it declined): the `Vec` resume over the rows left — up
            // to the row before the last, then the last, so both states are left.
            let resumed = self
                .inner
                .snapshot_computed_state(name).map_err(pyerr)?
                .map(|(state, _)| -> volas_core::Result<_> {
                    use volas_directive::exec::execute_resume;
                    let (mut tail, mut before, mut at) = (None, None, row);
                    if at + 1 < height {
                        let Some((more, b)) = execute_resume(led, node, &state, at + off, height - 1 + off, since)? else { return Ok(None); };
                        (tail, before, at) = (Some(more), Some(b), height - 1);
                    }
                    let Some((one, last)) = execute_resume(
                        led,
                        node,
                        before.as_deref().unwrap_or(&state),
                        at + off,
                        height + off,
                        since,
                    )? else { return Ok(None); };
                    let tail = match tail {
                        Some(mut tail) => {
                            tail.append(&one)?;
                            tail
                        }
                        None => one,
                    };
                    Ok(Some((tail, last, before)))
                }).transpose().map_err(pyerr)?.flatten();
            if let Some((tail, last, before)) = resumed {
                self.inner.update_computed_word_tail(name, row, &tail, Some(last), before, true).map_err(pyerr)?;
                return Ok(());
            }
        }
        if reach.history.recursive() && since < led.origin() {
            return self.replay_column(name, node, (row, height, since), None, &mut volas_core::MemoryBudget::host_default());
        }
        let (recomputed, state, before, anchors) =
            volas_directive::exec::execute_for_live_cache(led, node, self.inner.computed_state_bytes(name)).map_err(value_err)?;
        let from = if warm { row } else { 0 };
        let tail = recomputed.slice(off + from, recomputed.len()).map_err(pyerr)?;
        let anchors = if since == led.origin() { anchors } else { Vec::new() };
        self.inner.update_computed_anchors_with(name, anchors, |frame| {
            frame.continue_computed_buffers(name, from, &tail, state, before)
        }).map_err(pyerr)?;
        Ok(())
    }

    fn resume_cached_or_step(
        &mut self,
        name: &str,
        node: &Ast,
        position: (usize, usize),
        led: Option<&DataFrame>,
        live_recurrence: bool,
    ) -> PyResult<Option<f64>> {
        if live_recurrence {
            let value = self.inner.resume_computed(name, |live, prev, next, undo| {
                volas_directive::exec::step_resume_cache(led.unwrap_or(live), node, position, prev, next, undo)
            }).map_err(pyerr)?;
            if value.is_some() {
                return Ok(value);
            }
        }
        self.inner.resume_computed_value(name, |live, prev, _, next| {
            step_row(led.unwrap_or(live), node, prev, position, next)
        }).map_err(pyerr)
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
        if volas_directive::exec::requires_prefix_checkpoint(node) {
            return None;
        }
        let at = self.inner.origin() + row;
        (!self.inner.has_computed_pending(name, at)).then_some(at)
    }

    /// Stage a marked scalar step and its checkpoint before publishing either.
    #[inline(never)]
    fn step_with_pending(&mut self, name: &str, node: &Ast, row: usize, since: usize, whole: bool) -> PyResult<Option<f64>> {
        let mut checkpoint = None;
        let mut failure = None;
        let value = self.inner.resume_computed_value(name, |frame, previous, _, next| {
            let value = step_row(frame, node, previous, (row, since), next)?;
            let candidate = (|| -> volas_core::Result<_> {
                let mut words = volas_core::reserve_rows(next.len(), "pending checkpoint state")?;
                words.extend_from_slice(next);
                volas_directive::exec::checkpoint(frame, node, Some(words), row + 1, whole)?
                    .map(volas_core::CheckpointRef::try_from).transpose()
            })();
            match candidate {
                Ok(point) => { checkpoint = point; Some(value) }
                Err(error) => { failure = Some(error); None }
            }
        }).map_err(pyerr)?;
        if let Some(error) = failure { return Err(pyerr(error)); }
        if value.is_some() {
            self.inner.set_computed_pending_ref(name, checkpoint);
        }
        Ok(value)
    }

    /// Advance a block using one live recurrence, then publish its pre-admitted endpoints.
    fn resume_cached(
        &mut self,
        name: &str,
        node: &Ast,
        (from, height, since, whole): (usize, usize, usize, bool),
        pending: Option<usize>,
    ) -> PyResult<bool> {
        use volas_directive::exec::{checkpoint, resume_cache};
        let origin = self.inner.origin();
        let Some(prior) = self.inner.computed_resume_buffer(name) else { return Ok(false); };
        let mark = pending.and_then(|row| row.checked_sub(origin))
            .map(|row| row + 1).filter(|&end| end > from && end <= height);
        let Some(resumed) = resume_cache(
            &self.inner, node, prior, from..height, since, mark, self.inner.computed_resume_resident(name),
        )
            .map_err(pyerr)? else { return Ok(false); };
        let kept = if let Some(end) = mark {
            checkpoint(&self.inner, node, resumed.marked, end, whole).map_err(pyerr)?
        } else {
            None
        };
        let kept = kept.map(volas_core::CheckpointRef::try_from).transpose().map_err(pyerr)?;
        self.inner.update_computed_tail(name, from, &resumed.output).map_err(pyerr)?;
        self.inner.set_computed_buffers(name, Some(resumed.final_state), Some(resumed.before_last));
        if mark.is_some() {
            self.inner.set_computed_pending_ref(name, kept);
        }
        Ok(true)
    }

    /// Resume cached column `name` from its carried state over its stale rows `[from,
    /// height)` (the `Vec` resume), leaving both states: several rows resume up to the
    /// last, then the last from the state before it — and, when they pass `pending` (the
    /// row the next drop of a bounded frame's head keeps), up to it first, keeping its
    /// checkpoint (`whole`: the frame holds the history's start). `false` (nothing
    /// written) when the column carries no state of row `from - 1` or a resume declines.
    #[inline(never)]
    fn resume_rows(
        &mut self,
        name: &str,
        node: &Ast,
        (from, height, since, whole): (usize, usize, usize, bool),
        pending: Option<usize>,
    ) -> PyResult<bool> {
        use volas_directive::exec::{checkpoint, execute_resume};
        let df = &self.inner;
        let split = pending
            .and_then(|p| p.checked_sub(df.origin()))
            .filter(|&t| t >= from && t + 1 < height);
        let resumed = self
            .inner
            .snapshot_computed_state(name).map_err(pyerr)?
            .map(|(state, _)| -> volas_core::Result<_> {
                // up to the pending row, when the rows pass it before the last
                let (mut tail, mut at, mut carried, kept) = match split {
                    Some(t) => {
                        let Some((head, at_t)) = execute_resume(df, node, &state, from, t + 1, since)? else { return Ok(None); };
                        let kept = checkpoint(df, node, Some(at_t.clone()), t + 1, whole)?;
                        (Some(head), t + 1, Some(at_t), kept)
                    }
                    None => (None, from, None, None),
                };
                // then up to the last row, and the last
                if at + 1 < height {
                    let Some((more, before)) = execute_resume(
                        df,
                        node,
                        carried.as_deref().unwrap_or(&state),
                        at,
                        height - 1,
                        since,
                    )? else { return Ok(None); };
                    match &mut tail {
                        Some(t) => t.append(&more)?,
                        None => tail = Some(more),
                    }
                    (at, carried) = (height - 1, Some(before));
                }
                let Some((one, last)) = execute_resume(
                    df,
                    node,
                    carried.as_deref().unwrap_or(&state),
                    at,
                    height,
                    since,
                )? else { return Ok(None); };
                let tail = match tail {
                    Some(mut t) => {
                        t.append(&one)?;
                        t
                    }
                    None => one,
                };
                Ok(Some((tail, last, carried, kept)))
            }).transpose().map_err(pyerr)?.flatten();
        let Some((tail, last, before, kept)) = resumed else {
            return Ok(false);
        };
        let at_last = pending == Some(self.inner.origin() + height - 1);
        let kept = if split.is_none() && at_last {
            let mut words = volas_core::reserve_rows(last.len(), "pending checkpoint state").map_err(pyerr)?;
            words.extend_from_slice(&last);
            volas_directive::exec::checkpoint(&self.inner, node, Some(words), height, whole).map_err(pyerr)?
        } else {
            kept
        };
        let kept = kept.map(volas_core::CheckpointRef::try_from).transpose().map_err(pyerr)?;
        self.inner.update_computed_word_tail(name, from, &tail, Some(last), before, true).map_err(pyerr)?;
        if split.is_some() || at_last {
            self.inner.set_computed_pending_ref(name, kept);
        }
        Ok(true)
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
        budget: &mut volas_core::MemoryBudget,
    ) -> PyResult<()> {
        let lost = || {
            PyValueError::new_err(format!(
                "cannot recompute '{name}' exactly: each of its values depends on every row \
                 before it, and this frame no longer holds the rows its history started on (a \
                 slice continues a recursive column only from its carried state, which a write \
                 discards; a windowed frame keeps the history of the directives declared in \
                 max_lookback). Recompute it on the frame that holds its whole history."
            ))
        };
        // over the frame's lead too, when it keeps one: an operand of the recursion reads
        // the rows before row 0 (a checkpoint at a selection's boundary replays from row 0)
        let base = &self.inner;
        let led = (self.inner.lead_rows() > 0)
            .then(|| self.inner.led(base, self.inner.lead_rows()))
            .transpose()
            .map_err(pyerr)?;
        let df = led.as_ref().unwrap_or(base);
        let off = df.height() - height;
        // an input the directive cannot read (an int64 past 2^53) is its own error — in the
        // rows the frame holds, or in those dropped without a checkpoint
        let fail = || match self.inner.computed_history_lost(name) {
            Some(e) => value_err(e.clone()),
            None => match volas_directive::execute(df, node) {
                Err(e) => value_err(e),
                Ok(_) => lost(),
            },
        };
        let origin = self.inner.origin();
        let vouched = vr.max(self.logical_range().0);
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
                let (point, anchors) = volas_directive::stage_checkpoint_at(&self.inner, name, origin - 1)
                    .map_err(pyerr)?.ok_or_else(fail)?;
                (Cow::Owned(point), anchors)
            }
        };
        // the frame's first row the replay writes (the rows before it keep their values)
        let from = (checkpoint.at + 1).checked_sub(origin).ok_or_else(fail)?;
        if volas_directive::exec::requires_prefix_checkpoint(node) {
            let (tail, after, before) =
                volas_directive::exec::replay_live(df, node, &checkpoint, df.height(), since)
                    .map_err(pyerr)?
                    .ok_or_else(fail)?;
            return self.inner.update_computed_anchors_with(name, anchors, |frame| {
                frame.continue_computed(name, from, &tail, after, before)
            }).map_err(pyerr);
        }
        if checkpoint.state.is_none() {
            let (tail, last, before, kept) =
                volas_directive::exec::replay_raw(df, node, &checkpoint, pending)
                    .map_err(pyerr)?
                    .ok_or_else(fail)?;
            let kept = kept.map(volas_core::CheckpointRef::try_from).transpose().map_err(pyerr)?;
            return self.inner.update_computed_anchors_with(name, anchors, |frame| {
                frame.continue_computed(name, from, &tail, last, before)?;
                if kept.is_some() { frame.set_computed_pending_ref(name, kept); }
                Ok(())
            }).map_err(pyerr);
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
                volas_directive::exec::replay(df, node, at, end, since)
                    .map_err(pyerr)?
                    .ok_or_else(fail)?;
            if !part.is_empty() {
                match &mut tail {
                    Some(tail) => tail.append(&part).map_err(pyerr)?,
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
        }).map_err(pyerr)
    }
}

#[cfg(test)]
mod replay_publication_tests {
    use pyo3::exceptions::PyMemoryError;
    use volas_core::{Checkpoint, CheckpointRef, Column, MemoryBudget, Reach, dataframe::History};

    use super::*;

    const NAME: &str = "ema:3";

    fn cached_frame() -> (PyDataFrame, Ast) {
        let mut frame = DataFrame::new(vec!["close".into()], vec![Column::f64((1..=8).map(f64::from).collect())], None).unwrap();
        let parsed = volas_directive::parse(NAME).unwrap();
        let node = PyDataFrame::bind(&frame, &parsed, NAME).unwrap();
        let state = volas_directive::exec::initial_state(&frame, &node, 3).unwrap().unwrap();
        frame.set_computed_column(NAME, Column::f64(vec![-10.0; 8]), std::sync::Arc::new(node.clone()),
            Reach { lookback: 2, resume: 0, continuation: 2, history: History::Carried }).unwrap();
        frame.set_computed_states(NAME, Some(vec![12.0]), Some(vec![11.0])).unwrap();
        frame.set_computed_checkpoint(NAME, Ok(Checkpoint::with_state(2, state.try_into().unwrap()))).unwrap();
        frame.set_computed_pending(NAME, Some(Checkpoint::with_state(1, vec![10.0].try_into().unwrap()))).unwrap();
        (PyDataFrame::plain(frame).unwrap(), node)
    }

    #[test]
    fn a_declined_replay_publication_is_a_python_memory_error() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let (mut frame, node) = cached_frame();
            let before = frame.inner.continuation().unwrap();
            let values = frame.inner.column(NAME).unwrap().clone();
            let mut budget = MemoryBudget::with_cap(Some(0));
            let error = frame.replay_column(NAME, &node, (3, 8, 0), Some(4), &mut budget).unwrap_err();
            assert!(error.is_instance_of::<PyMemoryError>(py));
            assert_eq!(budget.committed(), 0);
            assert_eq!(frame.inner.continuation().unwrap(), before);
            assert_eq!(*frame.inner.column(NAME).unwrap(), values);
            assert!(frame.inner.has_computed_pending(NAME, 1));
            assert!(!frame.inner.has_computed_pending(NAME, 4));
        });
    }

    #[test]
    fn replay_header_failure_rolls_back_the_terminal_pair_tail_and_pending_point() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let (mut frame, node) = cached_frame();
            let before = frame.inner.continuation().unwrap();
            let values = frame.inner.column(NAME).unwrap().clone();
            let mut budget = MemoryBudget::host_default();
            let (result, fired) = crate::entry_budget::refuse_next_layout(CheckpointRef::HEADER_BYTES, align_of::<usize>(), || {
                frame.replay_column(NAME, &node, (3, 8, 0), Some(4), &mut budget)
            });
            assert!(fired);
            assert!(result.unwrap_err().is_instance_of::<PyMemoryError>(py));
            assert_eq!(budget.committed(), 0);
            assert_eq!(frame.inner.continuation().unwrap(), before);
            assert_eq!(*frame.inner.column(NAME).unwrap(), values);
            assert!(frame.inner.has_computed_pending(NAME, 1));
            assert!(!frame.inner.has_computed_pending(NAME, 4));

            frame.replay_column(NAME, &node, (3, 8, 0), Some(4), &mut budget).unwrap();
            assert_eq!(frame.inner.column(NAME).unwrap().as_f64().unwrap(), &[-10., -10., -10., 3., 4., 5., 6., 7.]);
            assert!(frame.inner.has_computed_pending(NAME, 4));
            assert_ne!(frame.inner.continuation().unwrap(), before);
        });
    }

    #[test]
    fn a_declined_replay_cannot_publish_anchors_from_its_lead() {
        use volas_core::dataframe::{ComputedContinuation, Continuation};

        crate::entry_budget::initialize();
        Python::attach(|py| {
            let mut inner = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0; 8])], None).unwrap();
            let node = PyDataFrame::bind(&inner, &volas_directive::parse(NAME).unwrap(), NAME).unwrap();
            inner.set_column(NAME, Column::f64(vec![-10.0; 8])).unwrap();
            let continuation = Continuation {
                origin: 600, stale_by_write: true, lead_rows: 600,
                lead: vec![("close".into(), Column::f64(vec![1.0; 600]))],
                computed: vec![ComputedContinuation {
                    name: NAME.into(), valid_rows: 0, since: 0, first_present: None,
                    state: None, state_before_last: None, checkpoint: None, lost: None,
                }],
            };
            let bind = |_: &str| -> volas_core::Result<(volas_core::Directive, Reach)> {
                Ok((std::sync::Arc::new(node.clone()), Reach { lookback: 2, resume: 0, continuation: 2, history: History::Carried }))
            };
            let inner = inner.with_continuation(continuation, bind, |_, _| true).unwrap();
            let mut frame = PyDataFrame::plain(inner).unwrap();
            let before = frame.inner.continuation().unwrap();
            let mut budget = MemoryBudget::with_cap(Some(0));
            let error = frame.replay_column(NAME, &node, (0, 8, 0), Some(603), &mut budget).unwrap_err();
            assert!(error.is_instance_of::<PyMemoryError>(py));
            assert!(error.to_string().contains("checkpoint replay publication"));
            assert_eq!(frame.inner.continuation().unwrap(), before);
            assert!(frame.inner.computed_anchors_ref(NAME).unwrap().nearest(599).is_none());
            assert!(!frame.inner.has_computed_pending(NAME, 603));
            assert_eq!(frame.inner.column(NAME).unwrap().as_f64().unwrap(), &[-10.0; 8]);

            frame.replay_column(NAME, &node, (0, 8, 0), Some(603), &mut MemoryBudget::host_default()).unwrap();
            assert_eq!(frame.inner.column(NAME).unwrap().as_f64().unwrap(), &[1.0; 8]);
            assert_eq!(frame.inner.computed_anchors_ref(NAME).unwrap().nearest(599).unwrap().at, 511);
            assert!(frame.inner.has_computed_pending(NAME, 603));
        });
    }
}
