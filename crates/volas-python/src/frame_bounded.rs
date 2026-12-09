//! A bounded rolling-window frame (`window=` / `max_lookback=`) and its history: how
//! many rows it retains, which directives it computes exactly, and the compaction that
//! drops its head while every recursive column keeps the checkpoint of its history.
//!
//! The frame shows its last `window` rows and keeps a hidden margin of `max_lookback`
//! rows behind them (and at least `max_lookback + 2` rows in all, so a replaced last row
//! resumes from the row before it, which reads `max_lookback + 1` rows behind). Its
//! physical rows grow to twice that retention, then the head is dropped back to it —
//! amortized O(1) per row, memory bounded.
//!
//! A value that depends only on a trailing window of `lookback` rows (no recursion
//! anywhere — the sliding sums are exact, so a running accumulator is window-local too)
//! is computed exactly from the retained rows whenever `lookback <= max_lookback`. A
//! recursion depends on every row before: the frame computes it exactly only when it is
//! **declared** in `max_lookback` — computed at construction over the whole seed, then
//! carried across every drop by a checkpoint (`volas_core::Checkpoint`) from which a
//! recompute replays. Anything else requested on a windowed frame cannot be exact and
//! raises, naming the two correct paths: declare it, or compute it on an unbounded frame.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use volas_core::{History, IndicatorOptions, Replay};
use volas_directive::types::Ast;
use volas_directive::{parse, stringify};

#[allow(unused_imports)]
use crate::*;

/// The windowed-frame lookback bound — how `max_lookback=` is supplied: either an
/// explicit row count, or a list of directives whose warm-up and resume reach
/// determine it.
pub(crate) enum LookbackBound {
    Count(i128),
    Directives(Vec<String>),
}

impl<'py> FromPyObject<'_, 'py> for LookbackBound {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        match crate::convert::index_integer(&ob)? {
            Some(integer) => Ok(Self::Count(integer.extract()?)),
            None => Ok(Self::Directives(crate::sequence::string_items(&ob, "lookback directives")?)),
        }
    }
}

/// A bounded frame's retention (see the module docs). Every count is checked when it is
/// made, so retaining and dropping never overflow.
#[derive(Clone)]
pub(crate) struct WindowState {
    /// The output window M — the logical row count once warmed.
    pub(crate) window: usize,
    /// The hidden margin (`max_lookback`), shared by evaluation and continuation.
    pub(crate) lookback: usize,
    /// The rows retained after a drop: `window + lookback`, at least `lookback + 2`.
    pub(crate) capacity: usize,
    /// The physical row count that triggers a drop: twice the capacity.
    bound: usize,
    /// The columns the frame keeps by declaration (canonical names): those declared in
    /// `max_lookback`, and the cached columns a copied source brought.
    declared: Vec<String>,
}

impl WindowState {
    /// The retention of a `window`-row frame with a `lookback`-row margin; a count that
    /// does not fit in a machine word is a `ValueError`.
    fn new(window: usize, lookback: usize) -> PyResult<WindowState> {
        let too_large = || {
            PyValueError::new_err(format!(
                "window={window} with max_lookback={lookback} is too large: the frame could not \
                 count the rows it retains"
            ))
        };
        let capacity = window.max(2).checked_add(lookback).ok_or_else(too_large)?;
        let bound = capacity.checked_mul(2).ok_or_else(too_large)?;
        Ok(WindowState {
            window,
            lookback,
            capacity,
            bound,
            declared: Vec::new(),
        })
    }

    /// The retention of a `window`-row frame with a `lookback`-row margin that keeps the
    /// `declared` columns — a serialized frame's ([`declared`](Self::declared)).
    pub(crate) fn restored(window: usize, lookback: usize, declared: Vec<String>) -> PyResult<WindowState> {
        if window == 0 {
            return Err(PyValueError::new_err("window must be a positive integer"));
        }
        Ok(WindowState { declared, ..WindowState::new(window, lookback)? })
    }

    /// The columns the frame keeps by declaration (canonical names).
    pub(crate) fn declared(&self) -> &[String] {
        &self.declared
    }

    /// The window and its margin, `window + max_lookback` rows: the rows its labels stay
    /// unique over.
    pub(crate) fn window_and_margin(&self) -> usize {
        self.window + self.lookback // fits: at most `capacity`
    }

    /// A restored retention ([`WindowState::restored`]) as the frame's own — what
    /// [`bound`](PyDataFrame::bound) and the drops keep true of a windowed frame: every
    /// cached column reads no more rows than the margin holds, every declared column is
    /// cached, and the rows held are below the drop bound. Anything else is a `ValueError`.
    pub(crate) fn admit_restored<'a>(
        &self,
        height: usize,
        cached: impl IntoIterator<Item = (&'a str, &'a Ast)>,
        is_computed: impl Fn(&str) -> bool,
    ) -> PyResult<()> {
        let refuse = |why: String| PyValueError::new_err(format!("the window state is not the frame's own: {why}"));
        for (name, node) in cached {
            let lookback = PyDataFrame::kept_margin(node);
            if lookback > self.lookback {
                return Err(refuse(format!(
                    "it keeps {} rows before each row (max_lookback), and the cached column '{name}' reads {lookback}",
                    self.lookback
                )));
            }
        }
        let mut seen = std::collections::HashSet::with_capacity(self.declared.len());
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

/// A windowed frame's construction arguments, validated: its retention and the declared
/// directives (`max_lookback=[...]`), parsed.
pub(crate) struct Bounds {
    state: WindowState,
    declared: Vec<String>,
    options: IndicatorOptions,
    require_directive: bool,
}

fn missing_directive_declaration() -> PyErr {
    PyValueError::new_err("non-default indicator options require a directive in columns or max_lookback")
}

pub(crate) fn require_directive_declaration(bounds: &mut Option<Bounds>) -> PyResult<()> {
    let bounds = bounds.as_mut().filter(|bounds| !bounds.declared.is_empty())
        .ok_or_else(missing_directive_declaration)?;
    bounds.require_directive = true;
    Ok(())
}

/// Validate the windowing arguments — before any data is touched. `max_lookback` only
/// applies with `window`; with `window` it is required, an int or a non-empty list of
/// directives (whose largest lookback or resume reach is the margin).
pub(crate) fn bounds(
    window: Option<i128>,
    max_lookback: Option<LookbackBound>,
    options: IndicatorOptions,
) -> PyResult<Option<Bounds>> {
    let Some(w) = window else {
        if max_lookback.is_some() {
            return Err(PyValueError::new_err(
                "max_lookback only applies to a windowed frame — pass window=",
            ));
        }
        return Ok(None);
    };
    if w < 1 {
        return Err(PyValueError::new_err("window must be a positive integer"));
    }
    let w = non_negative("window", w)?;
    let (lookback, declared) = match max_lookback {
        None => {
            return Err(PyValueError::new_err(
                "a windowed frame needs its lookback bound — pass max_lookback= \
                 (an int, or a list of directives to derive it from)",
            ))
        }
        Some(LookbackBound::Count(l)) => (non_negative("max_lookback", l)?, Vec::new()),
        Some(LookbackBound::Directives(inds)) => {
            if inds.is_empty() {
                return Err(PyValueError::new_err(
                    "max_lookback=[] declares no directive — pass the directives the frame \
                     computes, or an int (max_lookback=0 for none)",
                ));
            }
            // Any valid directive may be declared, including a raw column (lookback
            // zero). Bare names are bound against the constructed frame in `bound`,
            // where a column such as `ma` need not be a usable bare command.
            let mut max = 0usize;
            for d in &inds {
                let node = parse(d).map_err(directive_err)?;
                let reach = volas_directive::lookback::reach(&node);
                max = max.max(reach.lookback).max(reach.resume);
            }
            (max, inds)
        }
    };
    Ok(Some(Bounds {
        state: WindowState::new(w, lookback)?,
        declared,
        options,
        require_directive: false,
    }))
}

impl PyDataFrame {
    /// This freshly built frame, bounded by `bounds` when given (see [`bound`](Self::bound)).
    pub(crate) fn bounded(mut self, bounds: Option<Bounds>) -> PyResult<Self> {
        Self::validate_schema(&self.inner)?;
        if let Some(b) = bounds {
            self.bound(b)?;
        }
        Ok(self)
    }

    /// Make this freshly built frame bounded: every cached column it carries (a copied
    /// source's) and every declared directive must be one the window keeps exactly; the
    /// declared ones are computed over all the given rows — the whole history — and
    /// cached; then the head beyond the retention is dropped, each recursive column
    /// keeping the checkpoint of its history.
    fn bound(
        &mut self,
        Bounds {
            mut state,
            declared,
            options,
            require_directive,
        }: Bounds,
    ) -> PyResult<()> {
        let cached: Vec<String> = self
            .inner
            .names()
            .iter()
            .filter(|n| self.inner.is_computed(n))
            .cloned()
            .collect();
        state.declared = cached.clone();
        self.window = Some(state);
        for name in &cached {
            let directive = std::sync::Arc::clone(
                self.inner
                    .computed_directive(name)
                    .expect("a cached column"),
            );
            self.check_kept(bound_directive(&directive), name)?;
        }
        self.checkpoint_carried_states()?;
        let mut nodes = Vec::with_capacity(declared.len());
        for text in &declared {
            let parsed = parse(text).map_err(directive_err)?;
            let node = Self::bind(&self.inner, &parsed, text)?;
            if matches!(node.node(), volas_directive::types::Node::Data(_)) {
                continue; // explicitly classified data declaration: no cache or warm-up
            }
            self.check_kept(&node, text)?;
            let storage = stringify(&node);
            self.check_declarable(&storage, text)?;
            nodes.push((storage, std::sync::Arc::new(node)));
        }
        if require_directive && nodes.is_empty() {
            return Err(missing_directive_declaration());
        }
        for (canonical, node) in &nodes {
            if self.inner.is_computed(canonical) {
                self.require_cached_options(canonical, options)?;
            } else {
                self.cache_new(canonical, node, options)?;
            }
            let declarations = &mut self.window.as_mut().expect("bounded above").declared;
            if !declarations.contains(canonical) {
                declarations.push(canonical.clone());
            }
        }
        self.maybe_compact()?;
        Ok(())
    }

    /// A declaration is kept as a cached column under its canonical name: a data column
    /// owning that directive identity leaves no place for it, so the declaration is
    /// refused (never accepted and then left uncomputed).
    fn check_declarable(&self, canonical: &str, text: &str) -> PyResult<()> {
        let Some(actual) = Self::data_column_name(&self.inner, canonical, true) else {
            return Ok(());
        };
        if actual == canonical {
            return Err(PyValueError::new_err(format!(
                "cannot declare '{text}': its column name '{canonical}' is a data column of this \
                 DataFrame. Rename the data column — df.rename(columns={{'{canonical}': \
                 '{canonical}_data'}}) — or declare another directive."
            )));
        }
        Err(PyValueError::new_err(format!(
            "cannot declare '{text}': its column name '{canonical}' shares directive identity \
             with data column '{actual}' of this DataFrame. Rename the data column — \
             df.rename(columns={{'{actual}': '{actual}_data'}}) — or declare another directive."
        )))
    }

    /// `node` (spelled `text`) reads no more rows than the bounded margin holds.
    fn check_kept(&self, node: &Ast, text: &str) -> PyResult<()> {
        let w = self.window.as_ref().expect("a bounded frame");
        let lookback = Self::kept_margin(node);
        if lookback > w.lookback {
            return Err(PyValueError::new_err(format!(
                "cannot keep '{text}' on a windowed frame with max_lookback={}: it reads {lookback} \
                 rows before each row. Declare it in max_lookback, or drop the column first.",
                w.lookback
            )));
        }
        Ok(())
    }

    /// With a fixed margin, a finite directive can recompute from its lookback.
    /// A carried directive must also be able to resume from the retained boundary.
    fn kept_margin(node: &Ast) -> usize {
        let reach = volas_directive::lookback::reach(node);
        if reach.history.recursive() { reach.lookback.max(reach.resume) } else { reach.lookback }
    }

    /// Whether a directive requested after construction (`df[d]`, `df[[...]]`,
    /// `df.exec(d)`) can be computed exactly on this frame — always on an unbounded one;
    /// on a bounded one only a class-1 directive (it depends on a trailing window with no
    /// running accumulator) whose window the margin holds. Classes 2 and 3 must be
    /// declared at construction. The error names the two correct paths — or, for a
    /// directive this frame already caches, its column.
    pub(crate) fn admit_bound(&self, bound: &Ast, text: &str) -> PyResult<()> {
        let Some(w) = &self.window else { return Ok(()) };
        let reach = volas_directive::lookback::reach(bound);
        let why = match reach.history {
            History::Window if reach.lookback <= w.lookback => return Ok(()),
            History::Window => format!(
                "it reads {} rows before each row, more than the {} it keeps (max_lookback)",
                reach.lookback, w.lookback
            ),
            History::Accumulator => {
                "it carries a running accumulator (a class-2 directive)".to_string()
            }
            History::Counted => "it counts a run of rows (a class-3 directive)".to_string(),
            History::Carried => format!(
                "each of its values depends on every row before it, and the frame keeps only its \
                 last {} rows",
                w.capacity
            ),
        };
        let canonical = stringify(bound);
        if self.inner.is_computed(&canonical) {
            return Err(PyValueError::new_err(format!(
                "cannot compute '{text}' from this windowed frame's rows: {why}. It is declared — \
                 read its column df['{canonical}']."
            )));
        }
        Err(PyValueError::new_err(format!(
            "cannot compute '{text}' on this windowed frame: {why}. Declare it when constructing \
             the frame — DataFrame(data, window={}, max_lookback=[..., '{text}']) — and read its \
             column df['{text}'], or compute it on an unbounded frame.",
            w.window
        )))
    }

    /// Keep only declarations whose cached column survived a successful data write.
    pub(crate) fn prune_window_declarations(&mut self) {
        if let Some(window) = &mut self.window {
            window.declared.retain(|name| self.inner.is_computed(name));
        }
    }

    /// The physical start of the currently retained window and margin.
    pub(crate) fn retained_start(&self) -> usize {
        self.window.as_ref().map_or(0, |w| self.inner.height().saturating_sub(w.window_and_margin()))
    }

    /// Whether every declared column's recorded first output is at or before the first
    /// visible row, with its history still recoverable. Reads only that record, never
    /// a column's values: the frame records it at every data change
    /// ([`observe_warmup`](Self::observe_warmup)).
    pub(crate) fn warmed(&self, w: &WindowState) -> bool {
        let first_visible = self.inner.origin() + self.logical_range().0;
        w.declared.iter().all(|name| self.inner.computed_warmed_at(name, first_visible))
    }

    /// After a data change of a bounded frame: refresh each cached column whose first
    /// output is still unknown, before compaction can drop the rows it reads. Columns
    /// that know theirs stay lazy, so a warmed frame pays nothing here.
    pub(crate) fn observe_warmup(&mut self) {
        let Some(w) = &self.window else { return };
        let window = volas_directive::frame_runtime::CacheWindow {
            retained_start: self.retained_start(),
            visible_start: self.logical_range().0,
            capacity: w.capacity,
        };
        if volas_directive::frame_runtime::observe_cold(&mut self.inner, Some(window)) {
            self.record_write();
        }
    }

    /// After rows were added: once the physical rows reach the drop bound, drop the head
    /// down to the retention (amortized O(1) per row). No-op when unbounded.
    pub(crate) fn maybe_compact(&mut self) -> PyResult<()> {
        let Some(w) = &self.window else { return Ok(()) };
        if self.inner.height() >= w.bound {
            self.compact(w.capacity)?;
        }
        Ok(())
    }

    /// Keep the last `keep` rows. Every recursive column whose history starts in the
    /// dropped rows first moves its checkpoint to the new head — replaying it over the
    /// dropped rows, or capturing it from the history the frame holds — so a later
    /// recompute replays from there. Nothing is refreshed: a stale column stays stale (its
    /// cursor and carried states move with the rows, `DataFrame::retain_tail`), and the
    /// checkpoint reads input rows only, so dropping never fails. A recursion whose
    /// checkpoint cannot be formed keeps none; recomputing it then raises.
    fn compact(&mut self, keep: usize) -> PyResult<()> {
        let h = self.inner.height();
        debug_assert!(keep < h);
        self.inner.admit_compact_tail_bytes(keep).map_err(pyerr)?;
        let origin = self.inner.origin();
        let head = origin + (h - keep); // the absolute position of the first kept row
        let carried = self.inner.carried_histories();
        let mut updates = Vec::with_capacity(carried.len());
        for (name, resume, since) in carried {
            if since >= head {
                continue; // its history starts in the kept rows
            }
            // the last row before the kept rows whose operands the kept rows recompute
            let end = head + resume - origin; // frame rows the checkpoint covers
            let at = origin + end - 1;
            let frame = &self.inner;
            let checkpoint_at = if let Some(point) = frame.computed_pending_checkpoint(&name, at) {
                let directive = frame.computed_directive(&name).expect("a cached column");
                let raw_start = Replayer.checkpoint_raw_start(directive, point).map_err(pyerr)?;
                if raw_start.is_none_or(|start| start >= head) {
                    updates.push((name, volas_core::CompactionCheckpoint::PromotePending { at }));
                    continue;
                }
                at
            } else {
                // A carried terminal state may already cover the new boundary.
                frame.computed_checkpoint(&name).map_or(at, |cp| cp.at.max(at))
            };
            let checkpoint = match volas_directive::checkpoint_for_retention(frame, &name, checkpoint_at, head) {
                Ok(None) if checkpoint_at != at => volas_directive::checkpoint_for_retention(frame, &name, at, head),
                result => result,
            };
            let checkpoint = match checkpoint {
                // An unreadable operand invalidates the cached history. The original
                // error is still available when the caller next reads the directive.
                Err(error @ VolasError::Overflow(_)) => Err(Some(error)),
                Err(error) => return Err(pyerr(error)),
                Ok(Some(checkpoint)) => Ok(checkpoint),
                Ok(None) => match frame.computed_history_lost(&name) {
                    Some(why) => Err(Some(why.clone())),
                    None => {
                        let directive = frame.computed_directive(&name).expect("a cached column");
                        let options = frame.computed_options(&name).expect("the carried column is computed");
                        match volas_directive::execute(frame, bound_directive(directive), options) {
                            Ok(_) => Err(None),
                            Err(error @ VolasError::Overflow(_)) => Err(Some(error)),
                            Err(error) => return Err(pyerr(error)),
                        }
                    }
                },
            };
            updates.push((name, volas_core::CompactionCheckpoint::Set(checkpoint)));
        }
        self.inner
            .compact_tail_with_checkpoints(keep, &Replayer, updates)
            .map_err(pyerr)?;
        self.record_write();
        Ok(())
    }

    /// A recursion the frame carries in a state whose history started before the frame's
    /// row 0 (a source frame's tail) and of which it keeps no point — no checkpoint, and
    /// not its start in its lead: its checkpoint is that state, as of its last valid row,
    /// with the inputs a resume from it reads — when the frame holds them.
    fn checkpoint_carried_states(&mut self) -> PyResult<()> {
        let origin = self.inner.origin();
        let held = origin - self.inner.lead_rows(); // the first row the frame holds
        for (name, meta) in self.inner.computed_columns() {
            if !meta.reach.history.recursive()
                || meta.since >= held
                || self.inner.computed_checkpoint(&name).is_some()
            {
                continue;
            }
            let cp = volas_directive::exec::checkpoint_cached(&self.inner, &name).map_err(pyerr)?;
            self.inner.set_computed_checkpoint(&name, cp.ok_or(None)).map_err(pyerr)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod compact_atomicity_tests {
    use pyo3::exceptions::PyMemoryError;
    use pyo3::prelude::*;
    use volas_core::{host_memory, Column, DataFrame};

    use super::*;

    #[test]
    fn compact_failure_leaves_checkpoints_and_pending_unchanged() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let cell_len = 16_000_000usize;
            let ncols = (host_memory() / (cell_len as u64 * 4) + 2) as usize;
            let big = "a".repeat(cell_len);
            let shared = Column::str(vec![
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                big.clone(),
                big.clone(),
                big.clone(),
                big,
            ]);
            let mut names = Vec::with_capacity(ncols + 1);
            let mut cols = Vec::with_capacity(ncols + 1);
            names.push("close".to_string());
            cols.push(Column::f64((1..=8).map(|i| i as f64).collect()));
            for i in 0..ncols {
                names.push(format!("s{i}"));
                cols.push(shared.clone());
            }
            let inner = DataFrame::new(names, cols, None).unwrap();
            let mut pf = PyDataFrame::plain(inner).unwrap();
            pf.window = Some(WindowState::new(2, 2).unwrap());

            for text in ["ema:3", "ema:4"] {
                let parsed = parse(text).unwrap();
                let bound = PyDataFrame::bind(&pf.inner, &parsed, text).unwrap();
                let canonical = stringify(&bound);
                assert_eq!(canonical, text);
                let node = std::sync::Arc::new(bound);
                pf.cache_new(&canonical, &node, IndicatorOptions::default()).unwrap();
                pf.window.as_mut().unwrap().declared.push(canonical);
            }

            let old_ema3 = volas_directive::checkpoint_at(&pf.inner, "ema:3", 1).unwrap().unwrap();
            let pending_ema3 = volas_directive::checkpoint_at(&pf.inner, "ema:3", 3).unwrap().unwrap();
            let old_ema4 = volas_directive::checkpoint_at(&pf.inner, "ema:4", 1).unwrap().unwrap();
            pf.inner.set_computed_checkpoint("ema:3", Ok(old_ema3.clone())).unwrap();
            pf.inner.set_computed_pending("ema:3", Some(pending_ema3)).unwrap();
            pf.inner.set_computed_checkpoint("ema:4", Ok(old_ema4.clone())).unwrap();
            assert!(pf.inner.has_computed_pending("ema:3", 3));
            assert_eq!(pf.inner.computed_checkpoint("ema:3"), Some(&old_ema3));
            assert_eq!(pf.inner.computed_checkpoint("ema:4"), Some(&old_ema4));

            let err = pf.compact(4).unwrap_err();
            assert!(err.is_instance_of::<PyMemoryError>(py), "expected MemoryError, got {err}");
            assert_eq!(pf.inner.height(), 8);
            assert_eq!(pf.inner.origin(), 0);
            assert!(
                pf.inner.has_computed_pending("ema:3", 3),
                "pending checkpoint was consumed before compact_tail succeeded"
            );
            assert_eq!(
                pf.inner.computed_checkpoint("ema:3"),
                Some(&old_ema3),
                "ema:3 checkpoint was overwritten before compact_tail succeeded"
            );
            assert_eq!(
                pf.inner.computed_checkpoint("ema:4"),
                Some(&old_ema4),
                "ema:4 checkpoint was overwritten before compact_tail succeeded"
            );

            // Second case: kept slice [10..16] is empty strings (passes early admission so
            // `compact` stages both PromotePending and Set updates), while lead [6..10] for
            // `ma:5` exceeds host RAM and fails inside `compact_tail_with_checkpoints`.
            let lead_ncols = (host_memory() / cell_len as u64 + 2) as usize;
            let lead_big = "b".repeat(cell_len);
            let mut lead_cells = vec![String::new(); 16];
            lead_cells[9] = lead_big;
            let lead_shared = Column::str(lead_cells);
            let mut lnames = Vec::with_capacity(lead_ncols + 1);
            let mut lcols = Vec::with_capacity(lead_ncols + 1);
            lnames.push("close".to_string());
            lcols.push(Column::f64((1..=16).map(|i| i as f64).collect()));
            for i in 0..lead_ncols {
                lnames.push(format!("s{i}"));
                lcols.push(lead_shared.clone());
            }
            let mut lpf = PyDataFrame::plain(DataFrame::new(lnames, lcols, None).unwrap()).unwrap();
            lpf.window = Some(WindowState::new(2, 4).unwrap());
            for text in ["ma:5", "ema:3", "ema:4"] {
                let parsed = parse(text).unwrap();
                let bound = PyDataFrame::bind(&lpf.inner, &parsed, text).unwrap();
                let canonical = stringify(&bound);
                assert_eq!(canonical, text);
                let node = std::sync::Arc::new(bound);
                lpf.cache_new(&canonical, &node, IndicatorOptions::default()).unwrap();
                lpf.window.as_mut().unwrap().declared.push(canonical);
            }
            let old_l3 = volas_directive::checkpoint_at(&lpf.inner, "ema:3", 4).unwrap().unwrap();
            let pending_l3 = volas_directive::checkpoint_at(&lpf.inner, "ema:3", 9).unwrap().unwrap();
            let old_l4 = volas_directive::checkpoint_at(&lpf.inner, "ema:4", 4).unwrap().unwrap();
            lpf.inner.set_computed_checkpoint("ema:3", Ok(old_l3.clone())).unwrap();
            lpf.inner.set_computed_pending("ema:3", Some(pending_l3)).unwrap();
            lpf.inner.set_computed_checkpoint("ema:4", Ok(old_l4.clone())).unwrap();
            assert!(lpf.inner.has_computed_pending("ema:3", 9));
            assert_eq!(lpf.inner.computed_checkpoint("ema:3"), Some(&old_l3));
            assert_eq!(lpf.inner.computed_checkpoint("ema:4"), Some(&old_l4));

            let err = lpf.compact(6).unwrap_err();
            assert!(err.is_instance_of::<PyMemoryError>(py), "expected MemoryError, got {err}");
            assert_eq!(lpf.inner.height(), 16);
            assert_eq!(lpf.inner.origin(), 0);
            assert!(
                lpf.inner.has_computed_pending("ema:3", 9),
                "pending checkpoint was consumed before lead-checked compaction succeeded"
            );
            assert_eq!(lpf.inner.computed_checkpoint("ema:3"), Some(&old_l3));
            assert_eq!(lpf.inner.computed_checkpoint("ema:4"), Some(&old_l4));
        });
    }
}
