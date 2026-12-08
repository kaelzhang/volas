//! Admission for evaluation, carried states, and checkpoint replay.

use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan, MemoryBudget, WorkspaceSlot};
use volas_core::{Result, VolasError};

use crate::operands::Frame;
use crate::types::{Ast, Bound, BoundNode, Command, Continuation, Node, UnaryOp};

use super::anchor_plan::AnchorPlan;

#[derive(Clone, Copy)]
pub(crate) enum ExecMode {
    Stateless,
    WithStates,
    ForCache { anchors: bool },
    RawReplay { raw_rows: usize },
}

/// Periodic capture starts after the seed, on an absolute grid. Its spacing
/// scales with the largest framed state, bounding total snapshot words by rows.
#[derive(Clone, Copy)]
pub(crate) struct AnchorSchedule {
    first_seeded_row: usize,
    pub(crate) spacing: usize,
    max_framed_words: usize,
}

impl AnchorSchedule {
    pub(crate) fn new(node: &Ast) -> Self {
        let (_, words) = super::anchor_plan::max_seeded_words(node.continuation());
        let recursive = crate::lookback::history(node).recursive();
        let first_seeded_row = if recursive { crate::lookback::lookback(node).saturating_add(1) } else { 1 };
        let max_framed_words = usize::try_from(words).unwrap_or(usize::MAX);
        let spacing = volas_core::dataframe::ANCHOR_SPACING.max(max_framed_words);
        Self { first_seeded_row, spacing, max_framed_words }
    }

    /// First grid boundary at or after the first eligible end and after `done`.
    pub(crate) fn next_end(self, since: usize, done: usize) -> Option<usize> {
        let minimum = since.checked_add(self.first_seeded_row)?.max(done.checked_add(1)?);
        minimum.div_ceil(self.spacing).checked_mul(self.spacing)
    }

    pub(crate) fn contains(self, since: usize, end: usize) -> bool {
        end >= since.saturating_add(self.first_seeded_row) && end.is_multiple_of(self.spacing)
    }

    pub(crate) fn range(
        self, node: &Ast, origin: usize, since: usize, done: usize, stop: usize, explicit: bool,
    ) -> (impl ExactSizeIterator<Item = usize>, AnchorPlan) {
        let (first, ends) = self.grid(origin, since, done, stop);
        let capture = if explicit {
            AnchorPlan::for_grid(node, first, self.spacing, ends.len(), true)
        } else {
            AnchorPlan::for_periodic(node, ends.len())
        };
        debug_assert!(explicit
            || capture.framed_words <= (ends.len() as u128).saturating_mul(self.max_framed_words as u128));
        (ends, capture)
    }

    pub(super) fn cache_range(
        self, df: Frame<'_>, node: &Ast, stop: usize, explicit: bool,
    ) -> (impl ExactSizeIterator<Item = usize> + use<>, AnchorPlan) {
        let origin = df.origin();
        let (first, ends) = self.grid(origin, origin, origin, stop);
        let count = ends.len();
        let capture = AnchorPlan::for_complete(df, node, count, ends.clone().next()).unwrap_or_else(|| {
            if explicit { AnchorPlan::for_grid(node, first, self.spacing, count, true) }
            else { AnchorPlan::for_periodic(node, count) }
        });
        debug_assert!(explicit
            || capture.framed_words <= (count as u128).saturating_mul(self.max_framed_words as u128));
        (ends, capture)
    }

    fn grid(self, origin: usize, since: usize, done: usize, stop: usize) -> (usize, std::iter::StepBy<std::ops::Range<usize>>) {
        let first = self.next_end(since, done).unwrap_or(usize::MAX).saturating_sub(origin);
        (first, (first..stop).step_by(self.spacing))
    }
}

/// The execution peak and state publications share one ledger. The mark
/// storage is allocated directly through the admitted plan.
pub struct DirectiveExecPlan {
    role: &'static str,
    rows: usize,
    output: u128,
    transient: u128,
    mark_count: usize,
    capture: AnchorPlan,
}

pub(crate) struct AdmittedDirective {
    pub(crate) marks: Vec<usize>,
    pub(crate) capture: AnchorPlan,
    pub(crate) storage: AdmittedWorkspace,
}

impl DirectiveExecPlan {
    pub(crate) fn prepare(
        df: Option<Frame<'_>>, node: &Ast, rows: usize, mode: ExecMode, capture: AnchorPlan,
        resident: u128,
    ) -> Self {
        if let Some(peak) = capture.complete_peak() {
            let output = (rows as u128).saturating_mul(size_of::<f64>() as u128);
            let transient = resident.saturating_add(peak.saturating_sub(output));
            return Self { role: "directive working values", rows, output, transient, mark_count: capture.mark_count, capture };
        }
        let (peak, output) = row_storage(df, node.node(), node.continuation());
        let height = rows as u128;
        let direct_bitmap = u128::from(output == 1);
        let validity = direct_bitmap * height.div_ceil(64) * 8;
        let operator_validity = nullable_operators(node.node()) * height.div_ceil(64) * 8;
        let rolling_scratch = indicator_scratch(df, node.node(), rows, df.map_or(0, |frame| frame.origin()), mode);
        let carried = match mode {
            ExecMode::Stateless => 0,
            ExecMode::WithStates | ExecMode::ForCache { .. } | ExecMode::RawReplay { .. } => {
                super::anchor_plan::terminal_bytes(node.continuation(), rows)
            }
        };
        let count = match mode {
            ExecMode::ForCache { anchors: false } | ExecMode::Stateless => 0,
            _ => capture.mark_count,
        };
        let capture_bytes = capture.framed_words.saturating_mul(8);
        let marks_bytes = (count as u128).saturating_mul(size_of::<usize>() as u128);
        let capture_scratch = capture.peak_bytes.saturating_sub(capture_bytes.saturating_add(marks_bytes));
        let operands = peak.saturating_sub(output).saturating_mul(height).saturating_add(resident);
        let output = output.saturating_mul(height).saturating_add(validity);
        let role = if let ExecMode::RawReplay { raw_rows } = mode {
            debug_assert!(raw_rows <= rows);
            "checkpoint raw rows"
        } else {
            "directive working values"
        };
        let chain_slots = match (mode, node.continuation()) {
            (ExecMode::Stateless, _) => 0,
            (_, Continuation::Chain(chain)) => chain.nodes.len() as u128 * size_of::<volas_core::Column>() as u128,
            _ => 0,
        };
        let gather_rows = match mode {
            ExecMode::RawReplay { .. } => rows,
            _ => df.map_or(rows, |frame| rows.min(frame.height())),
        };
        let gathered = gather_storage(df, node.node(), gather_rows);
        let replay = if matches!(mode, ExecMode::Stateless) { 0 } else {
            warm_replay_bytes(df, node.continuation(), rows)
        };
        let recurrence = recurrence_working_bytes(node.continuation(), mode);
        let transient = operands.saturating_add(chain_slots).saturating_add(gathered.max(replay))
            .saturating_add(operator_validity).saturating_add(rolling_scratch)
            .saturating_add(capture_scratch).saturating_add(marks_bytes)
            .saturating_add(carried).saturating_add(capture_bytes).saturating_add(recurrence);
        Self { role, rows: rows.max(count), output, transient, mark_count: count, capture }
    }

    /// Storage incurred by playing the retained prefix, before adding any
    /// backing columns to the caller's materialization budget.
    pub fn raw_replay_working_plan(node: &Ast, raw_rows: usize) -> Self {
        Self::prepare(None, node, raw_rows, ExecMode::RawReplay { raw_rows }, AnchorPlan::default(), 0)
    }

    /// Byte ceiling used by explicit checkpoint capture for this frame.
    #[doc(hidden)]
    pub fn checkpoint_capture_peak(df: &volas_core::DataFrame, node: &Ast) -> u128 {
        super::states::scheduled_plan(df, node, true).0.peak_bytes()
    }

    pub fn peak_bytes(&self) -> u128 {
        self.output.saturating_add(self.transient)
    }

    fn layout(&self, transient: u128) -> (MaterializationPlan, WorkspaceSlot) {
        let mut layout = MaterializationPlan::new(self.role, self.rows);
        let slot = layout.push_workspace(self.output, transient);
        (layout, slot)
    }

    pub(crate) fn admit(
        self, budget: &mut MemoryBudget, marks: Option<impl ExactSizeIterator<Item = usize>>,
    ) -> Result<AdmittedDirective> {
        if marks.as_ref().is_some_and(|marks| marks.len() != self.mark_count) {
            return Err(VolasError::Memory("checkpoint marks exceed the directive plan".into()));
        }
        let mut budget = budget.scope();
        budget.check_transient(self.rows, self.peak_bytes(), self.role)?;
        // Capture allocates both transient buffers and durable checkpoint owners.
        // The workspace can spend the request's spare capacity while the owners
        // continue to charge and release against that same request.
        let (layout, slot) = self.layout(budget.remaining().saturating_sub(self.output));
        let mut admitted = layout.admit(&mut budget)?;
        let storage = admitted.workspace_in_state_budget(slot, &mut budget)?;
        let mut rows = Vec::new();
        if let Some(marks) = marks {
            rows = storage.alloc_vec(self.mark_count, 0)?;
            rows.extend(marks);
        }
        admitted.finish();
        budget.commit();
        Ok(AdmittedDirective { marks: rows, capture: self.capture, storage })
    }

    pub(crate) fn admit_replay(
        self, frame: Frame<'_>, marks: Option<impl ExactSizeIterator<Item = usize>>,
    ) -> Result<AdmittedDirective> {
        let Some(storage) = frame.storage() else {
            return self.admit(&mut MemoryBudget::host_default(), marks);
        };
        if marks.as_ref().is_some_and(|marks| marks.len() != self.mark_count) {
            return Err(VolasError::Memory("checkpoint marks exceed the directive plan".into()));
        }
        storage.check(self.rows, self.peak_bytes())?;
        let mut rows = Vec::new();
        if let Some(marks) = marks {
            rows = storage.alloc_vec(self.mark_count, 0)?;
            rows.extend(marks);
        }
        Ok(AdmittedDirective { marks: rows, capture: self.capture, storage })
    }

    pub(crate) fn execution(df: Frame<'_>, node: &Ast, rows: usize, mode: ExecMode) -> Result<AdmittedWorkspace> {
        Self::execution_with_resident(df, node, rows, mode, 0)
    }

    pub(crate) fn execution_with_resident(
        df: Frame<'_>, node: &Ast, rows: usize, mode: ExecMode, resident: u128,
    ) -> Result<AdmittedWorkspace> {
        let plan = Self::prepare(Some(df), node, rows, mode, AnchorPlan::default(), resident);
        let (layout, slot) = plan.layout(plan.transient);
        let (admitted, workspace) = layout.admit_with_conditional_workspace(&mut MemoryBudget::host_default(), slot)?;
        admitted.finish();
        Ok(workspace)
    }

    pub(super) fn resume_storage(df: Frame<'_>, node: &Ast, rows: usize, carried_words: usize) -> Result<AdmittedWorkspace> {
        Self::resume_storage_in(df, node, rows, carried_words, 0)
    }

    pub(super) fn resume_storage_for(
        df: Frame<'_>, node: &Ast, rows: usize, state: &[f64], live_bytes: u128,
    ) -> Result<AdmittedWorkspace> {
        let frame = super::state::Node::read(state);
        let (working, scratch) = match (node.continuation(), frame.as_ref()) {
            (Continuation::Own(cmd), Some(frame)) if cmd.name == "mavp" && !frame.kernel.is_empty() => {
                super::mavp::Mavp::new(&cmd.args.values).warm_replay_rows(frame.kernel, rows).map_or((rows, 0), |joined| {
                    // Seeding a MAVP bank keeps joined prices and requests beside the output tail.
                    (joined, (2 * joined as u128 + rows as u128) * 8)
                })
            }
            (Continuation::Own(_), Some(frame)) => frame.unseeded_rows().map_or((rows, 0), |retained| {
                // The complete-input pass can see retained seed rows outside the frame.
                // Its output stays live while the terminal kernel is captured.
                let working = rows.saturating_add(retained);
                (working, working as u128 * 8)
            }),
            _ => (rows, 0),
        };
        Self::resume_storage_in(df, node, working, state.len(), live_bytes.saturating_add(scratch))
    }

    pub(super) fn resume_storage_in(df: Frame<'_>, node: &Ast, rows: usize, carried_words: usize, live_bytes: u128) -> Result<AdmittedWorkspace> {
        let retained = (carried_words as u128).saturating_mul(24).saturating_add(live_bytes);
        Self::prepare(Some(df), node, rows, ExecMode::WithStates, AnchorPlan::default(), retained)
            .admit(&mut MemoryBudget::host_default(), None::<std::iter::Empty<usize>>)
            .map(|plan| plan.storage)
    }

    pub(super) fn resume_own_in(
        df: Frame<'_>, node: &Ast, state: &[f64], rows: std::ops::Range<usize>, budget: &mut MemoryBudget,
    ) -> Result<AdmittedWorkspace> {
        let (extent, bytes) = Self::resume_own_layout(df, node, state, rows);
        Self::admit_resume(extent, bytes, budget)
    }

    fn resume_own_layout(
        df: Frame<'_>, node: &Ast, state: &[f64], rows: std::ops::Range<usize>,
    ) -> (usize, u128) {
        let start = match node.continuation() {
            Continuation::Own(cmd) => super::window_start(node, cmd, rows.start),
            _ => unreachable!("an owned continuation"),
        };
        let bytes = Self::resume_own_bytes(df, node, state, rows.clone(), start);
        (rows.end - start, bytes + AdmittedWorkspace::owner_bytes())
    }

    fn resume_own_bytes(
        df: Frame<'_>, node: &Ast, state: &[f64], rows: std::ops::Range<usize>, start: usize,
    ) -> u128 {
        let Continuation::Own(cmd) = node.continuation() else { unreachable!("an owned continuation") };
        let working = rows.end - start;
        let added = rows.len() as u128 * size_of::<f64>() as u128;
        let recursive = super::recursive(cmd);
        let saved = size_of_val(state) as u128;
        let prior = super::state::Node::read(state);
        let unseeded = recursive && prior.as_ref().is_some_and(|node| node.kernel.is_empty());
        let retained = prior.as_ref().map_or(0, super::state::Node::retained_rows);
        let gather = super::workset::resume_gather(
            df, cmd, start, rows.start, rows.end, retained, recursive || rows.start >= node.resume_rows(), unseeded,
        );
        let bound = super::bound(cmd);
        let kernel = prior.as_ref().map_or(0, |node| node.kernel.len());
        let width = if unseeded && retained.saturating_add(working) <= crate::lookback::lookback(node) {
            kernel
        } else {
            super::anchor_plan::kernel_max_len(&bound).unwrap_or(0)
        };
        let next = saved.saturating_add(width.saturating_sub(kernel) as u128 * 8);
        let stage_bytes = if unseeded && super::recurrence::codec(bound.name, bound.sub, bound.args).is_none() {
            let rows = working.saturating_add(retained);
            let (peak, output) = command_bytes(Some(df), cmd);
            peak.saturating_sub(output).saturating_mul(rows as u128)
                + indicator_scratch(Some(df), node.node(), rows, df.origin(), ExecMode::WithStates)
        } else if cmd.name == "mavp" {
            super::mavp::Mavp::new(&cmd.args.values).warm_replay_rows(prior.as_ref().map_or(&[], |node| node.kernel), working)
                .map_or(0, |joined| (2 * joined as u128 + added / 8) * 8)
        } else {
            0
        };
        let input = command_input_bytes(Some(df), cmd).0.saturating_mul(working as u128);
        let stage_kernel = (width as u128 * 8).max(kernel as u128 * 8);
        let step = if !recursive && super::resume_of(cmd) == crate::spec::Resume::Step { 2 * stage_kernel } else { stage_kernel };
        // The returned column owns a shared buffer beside the framed next state.
        let frame = added + next + stage_kernel.max(size_of::<volas_core::Column>() as u128);
        let peak = match gather {
            Some(gather) => {
                let mapped = gather.map + gather.values;
                let kernel = gather.operands + mapped + step + stage_bytes + if unseeded { next } else { 0 };
                let scatter = added + mapped + if unseeded { next } else { stage_kernel };
                kernel.max(scatter).max(frame)
            }
            None => (added + step + stage_bytes).max(frame),
        };
        input + saved + peak
    }

    fn admit_resume(rows: usize, bytes: u128, budget: &mut MemoryBudget) -> Result<AdmittedWorkspace> {
        let mut plan = MaterializationPlan::new("directive continuation", rows);
        let slot = plan.push_workspace(0, bytes);
        let (plan, workspace) = plan.admit_with_conditional_workspace(budget, slot)?;
        plan.finish();
        Ok(workspace.with_resident(AdmittedWorkspace::owner_bytes()))
    }

    pub(super) fn resume_chain_in(
        df: Frame<'_>, node: &Ast, state: &[f64], rows: std::ops::Range<usize>, budget: &mut MemoryBudget,
    ) -> Result<AdmittedWorkspace> {
        let (extent, bytes) = Self::resume_chain_layout(df, node, state, rows);
        Self::admit_resume(extent, bytes, budget)
    }

    fn resume_chain_layout(
        df: Frame<'_>, node: &Ast, state: &[f64], rows: std::ops::Range<usize>,
    ) -> (usize, u128) {
        let Continuation::Chain(chain) = node.continuation() else { unreachable!("a chained continuation") };
        let span = super::state::chain_span(state).unwrap_or(0);
        let held = rows.start.min(span);
        let working = held + rows.len();
        let working_bytes = working as u128 * 8;
        let added = rows.len() as u128 * 8;
        let mut slice = MaterializationPlan::new("directive continuation inputs", working);
        df.plan_owned_slice(rows.start - held, rows.end, &mut slice);
        // The owned slice and the slot table keep their shared column owners
        // live through the next node. The index has its own shared owner.
        let column = size_of::<volas_core::Column>() as u128;
        let slice_owners = (df.data().width() as u128 + 1) * column
            + size_of::<volas_core::Index>() as u128;
        let mut live = slice.peak_bytes() + size_of_val(state) as u128
            + slice_owners + chain.nodes.len() as u128 * column;
        let next = size_of_val(state) as u128
            + (chain.span.saturating_sub(span) as u128) * (chain.nodes.len() as u128) * 8;
        let mut peak = live;
        let mut at = 1;
        for own in &chain.nodes {
            let Some((saved, _)) = super::state::chain_node(state, &mut at, span) else { break; };
            let Continuation::Own(cmd) = own.continuation() else { break; };
            let start = (rows.start - held) + super::window_start(own, cmd, held);
            let run = Self::resume_own_bytes(df, own, saved, rows.clone(), start)
                .saturating_sub(size_of_val(saved) as u128);
            let handoff = added + working_bytes + size_of_val(saved) as u128 + column;
            peak = peak.max(live + next + run.max(handoff));
            live += working_bytes + column;
        }
        let (top, _) = node_bytes(Some(df), &chain.top);
        peak = peak.max(live + next + top * working as u128 + 2 * column);
        (working, peak + AdmittedWorkspace::owner_bytes())
    }

    #[cfg(test)]
    pub(super) fn continuation_peak(
        df: Frame<'_>, node: &Ast, state: &[f64], rows: std::ops::Range<usize>,
    ) -> u128 {
        match node.continuation() {
            Continuation::Own(_) => Self::resume_own_layout(df, node, state, rows).1,
            Continuation::Chain(_) => Self::resume_chain_layout(df, node, state, rows).1,
            Continuation::None => unreachable!("a planned continuation"),
        }
    }

}

fn warm_replay_bytes(df: Option<Frame<'_>>, continuation: &Continuation, rows: usize) -> u128 {
    match continuation {
        Continuation::Own(cmd) if cmd.args.spec.history(&cmd.args) == crate::spec::History::Recursive => {
            // An unseeded continuation copies its retained and newly arrived
            // complete rows even when the original operands were borrowed.
            let lookback = cmd.args.spec.lookback_of(&cmd.args);
            let warm = crate::lookback::warm_span(lookback);
            let cells = super::workset::warm_replay_rows(df, cmd, rows, warm, lookback.saturating_add(1)) as u128;
            cells * (cmd.args.spec.series.len() as u128 + 2) * size_of::<f64>() as u128
        }
        Continuation::Chain(chain) => chain.nodes.iter()
            .map(|node| warm_replay_bytes(df, node.continuation(), rows)).max().unwrap_or(0),
        _ => 0,
    }
}

// Gathering holds a position map and one input copy per read. Nested commands
// gather sequentially while the other live expression buffers are in row_storage.
fn gather_storage(df: Option<Frame<'_>>, node: &BoundNode, rows: usize) -> u128 {
    let own = |cmd: &Command<Bound>| {
        if cmd.args.spec.history(&cmd.args) != crate::spec::History::Recursive {
            0
        } else {
            super::workset::gather_bytes(df, cmd, rows)
        }
    };
    match node {
        Node::Command(cmd) if cmd.args.slot.is_none() => {
            own(cmd).max(cmd.series.iter().map(|child| gather_storage(df, child, rows)).max().unwrap_or(0))
        }
        Node::Name(name) if df.is_none_or(|df| !df.has_column(name)) => {
            super::as_command(node).as_deref().map_or(0, own)
        }
        Node::Unary { operand, .. } => gather_storage(df, operand, rows),
        Node::Binary { left, right, .. } => gather_storage(df, left, rows).max(gather_storage(df, right, rows)),
        _ => 0,
    }
}

fn nullable_operators(node: &BoundNode) -> u128 {
    match node {
        Node::Unary { operand, .. } => 1 + nullable_operators(operand),
        Node::Binary { left, op, right } => {
            u128::from(!op.is_arithmetic()) + nullable_operators(left) + nullable_operators(right)
        }
        Node::Command(cmd) => cmd.series.iter().map(nullable_operators).sum(),
        _ => 0,
    }
}

fn indicator_scratch(df: Option<Frame<'_>>, node: &BoundNode, rows: usize, origin: usize, mode: ExecMode) -> u128 {
    let recurse = |node: &BoundNode| indicator_scratch(df, node, rows, origin, mode);
    let own = |cmd: &Command<Bound>| {
        let capture = !matches!(mode, ExecMode::Stateless);
        let warm_output = if capture && cmd.args.spec.uses_recovery_window()
            && rows >= cmd.args.spec.window_resume_reach(&cmd.args)
            && rows < crate::lookback::warm_span(cmd.args.spec.lookback_of(&cmd.args)).saturating_add(2)
        {
            rows as u128 * 8
        } else {
            0
        };
        if let Some(layout) = super::workset::kernel_workset(&super::bound(cmd), rows, capture) {
            return warm_output.saturating_add(layout.peak_bytes.saturating_sub(layout.retained_bytes));
        }
        // The optional booleans and the byte validity scratch coexist with the
        // boolean column while the binding packs the final validity bitmap.
        let bool_scratch = if matches!((cmd.name.as_str(), cmd.sub.as_deref()),
            ("style", Some("bullish" | "bearish"))) {
            rows as u128 * (size_of::<Option<bool>>() + size_of::<bool>()) as u128
        } else { 0 };
        // The doji average and its output coexist even with borrowed OHLC.
        let candle = if matches!((cmd.name.as_str(), cmd.sub.as_deref()), ("style", Some("doji"))) {
            rows as u128 * size_of::<f64>() as u128
        } else { 0 };
        let composite = super::window::composite_scratch(&super::bound(cmd), rows, origin);
        composite
            .max(super::workset::window_scratch(df, cmd, rows))
            .max(super::workset::trima_scratch(df, cmd, rows, !matches!(mode, ExecMode::Stateless)))
            .max(bool_scratch)
            .max(candle)
            .max(warm_output)
    };
    match node {
        Node::Unary { operand, .. } => recurse(operand),
        Node::Binary { left, right, .. } => recurse(left).max(recurse(right)),
        Node::Command(cmd) if cmd.args.slot.is_none() => {
            let period_slot = match cmd.name.as_str() {
                "stoch" | "stochf" => Some(0),
                "stochrsi" => Some(1),
                _ => None,
            };
            let extrema = period_slot.map_or(0, |slot| cmd.args.values[slot].as_usize().min(rows) as u128 * 16);
            extrema.max(own(cmd)).max(cmd.series.iter().map(recurse).max().unwrap_or(0))
        }
        Node::Name(name) if df.is_none_or(|frame| !frame.has_column(name)) => super::as_command(node)
            .as_deref().map_or(0, own),
        _ => 0,
    }
}

fn recurrence_working_bytes(continuation: &Continuation, mode: ExecMode) -> u128 {
    match continuation {
        Continuation::None => 0,
        Continuation::Own(cmd) => {
            let cmd = super::bound(cmd);
            super::recurrence::codec(cmd.name, cmd.sub, cmd.args).map_or(0, |codec| {
                codec.working_bytes(
                    !matches!(mode, ExecMode::Stateless),
                    matches!(mode, ExecMode::ForCache { .. } | ExecMode::WithStates),
                )
            })
        }
        Continuation::Chain(chain) => chain.nodes.iter().fold(0u128, |bytes, node| {
            bytes.saturating_add(recurrence_working_bytes(node.continuation(), mode))
        }),
    }
}

fn row_storage(df: Option<Frame<'_>>, root: &BoundNode, continuation: &Continuation) -> (u128, u128) {
    match continuation {
        Continuation::Chain(plan) => {
            let mut peak = 0u128;
            for (k, own) in plan.nodes.iter().enumerate() {
                peak = peak.max((k as u128).saturating_mul(8).saturating_add(node_bytes(df, own.node()).0));
            }
            let (top, output) = node_bytes(df, &plan.top);
            (peak.max((plan.nodes.len() as u128).saturating_mul(8).saturating_add(top)), output)
        }
        Continuation::Own(_) | Continuation::None => node_bytes(df, root),
    }
}

fn node_bytes(df: Option<Frame<'_>>, node: &BoundNode) -> (u128, u128) {
    match node {
        Node::Data(_) => (0, 0),
        Node::Name(name) if df.is_some_and(|frame| frame.has_column(name)) => (0, 0),
        Node::Name(_) => super::as_command(node).map_or((0, 0), |cmd| command_bytes(df, &cmd)),
        Node::Scalar(_) => (8, 8),
        Node::Command(cmd) if cmd.args.slot.is_some() => (0, 0),
        Node::Command(cmd) => command_bytes(df, cmd),
        Node::Unary { op, operand } => {
            let (op_peak, op_res) = node_bytes(df, operand);
            let out = if *op == UnaryOp::Not { 1 } else { 8 };
            (op_peak.max(op_res.saturating_add(out)), out)
        }
        Node::Binary { left, op, right } => {
            let (l_peak, l_res) = node_bytes(df, left);
            let (r_peak, r_res) = node_bytes(df, right);
            let out = if op.is_arithmetic() { 8 } else { 1 };
            let peak = l_peak
                .max(l_res.saturating_add(r_peak))
                .max(l_res.saturating_add(r_res).saturating_add(out));
            (peak, out)
        }
    }
}

fn command_input_bytes(df: Option<Frame<'_>>, cmd: &Command<Bound>) -> (u128, u128) {
    let mut kept = 0u128;
    let mut peak = 0u128;
    for (slot, default) in cmd.args.spec.series.iter().enumerate() {
        let (eval_peak, retained) = match crate::exec::operand(&cmd.series, slot) {
            Some(op) => operand_bytes(df, op),
            None => {
                let copy = column_copy_bytes(df, default);
                (copy, copy)
            }
        };
        peak = peak.max(kept.saturating_add(eval_peak));
        kept = kept.saturating_add(retained);
    }
    (peak, kept)
}

fn command_bytes(df: Option<Frame<'_>>, cmd: &Command<Bound>) -> (u128, u128) {
    let (peak, kept) = command_input_bytes(df, cmd);
    let out = command_output_bytes(cmd);
    if cmd.args.spec.projects_difference(&cmd.args) {
        return (peak.max(kept.saturating_add(out)), out);
    }
    let recursive = cmd.args.spec.history(&cmd.args) == crate::spec::History::Recursive;
    let extra = match cmd.name.as_str() {
        // The selection table and one stage output coexist with the final values.
        "mavp" => 24,
        "stoch_momentum" => 5 * 8,
        "crsi" => 4 * 8,
        "macdext" if cmd.sub.as_deref() == Some("histogram") => 16 + size_of::<volas_numeric::wide::Wide>() as u128,
        "stoch" | "stochf" | "macdext" => 16,
        "stochrsi" => 24,
        "dma" if cmd.sub.is_some() => 16,
        "apo" | "ppo" | "bias" | "dma" => 8,
        _ if recursive => 8,
        _ => 0,
    };
    let trima_slots: &[usize] = match cmd.name.as_str() {
        "ma" => &[1],
        "mavp" | "apo" | "ppo" => &[2],
        "macdext" => &[1, 3, 5],
        "stoch" => &[2, 4],
        "stochf" => &[2],
        "stochrsi" => &[3],
        _ => &[],
    };
    // A TRIMA capture over missing rows can keep its inner/outer SMA values
    // and the delayed input and output of its lagging SMA at the same time.
    let trima_scratch = if trima_slots.iter().any(|&slot| cmd.args.values.get(slot).is_some_and(|arg| arg.as_usize() == 5))
    {
        3 * 8
    } else { 0 };
    (peak.max(kept.saturating_add(out).saturating_add(extra).saturating_add(trima_scratch)), out)
}

fn operand_bytes(df: Option<Frame<'_>>, op: &BoundNode) -> (u128, u128) {
    match op {
        Node::Scalar(_) => (8, 8),
        Node::Data(name) => {
            let copy = column_copy_bytes(df, name);
            (copy, copy)
        }
        Node::Name(name) if df.is_some_and(|frame| frame.has_column(name)) => {
            let copy = column_copy_bytes(df, name);
            (copy, copy)
        }
        Node::Command(cmd) if let Some(slot) = cmd.args.slot => {
            let copy = df.and_then(|frame| frame.try_slot(slot))
                .map_or(0, |(column, _)| if column.as_f64().is_some() { 0 } else { 8 });
            (copy, copy)
        }
        Node::Command(_) | Node::Unary { .. } | Node::Binary { .. } => {
            let (eval_peak, res) = node_bytes(df, op);
            let peak = if res == 8 { eval_peak } else { eval_peak.max(res.saturating_add(8)) };
            (peak, 8)
        }
        _ => {
            let (eval_peak, res) = node_bytes(df, op);
            (eval_peak.max(res.saturating_add(8)), 8)
        }
    }
}

fn column_copy_bytes(df: Option<Frame<'_>>, name: &str) -> u128 {
    match df {
        None => 8,
        Some(frame) => match frame.column(name) {
            Ok(col) if col.as_f64().is_none() => 8,
            _ => 0,
        },
    }
}

fn command_output_bytes(cmd: &Command<Bound>) -> u128 {
    match (cmd.name.as_str(), cmd.sub.as_deref()) {
        ("increase" | "repeat", _) | ("style", Some("bullish" | "bearish")) => 1,
        _ => 8,
    }
}


#[cfg(test)]
pub(crate) fn test_workspace(bytes: usize) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("test directive workspace", 1);
    let slot = plan.push_workspace(0, bytes as u128);
    let mut admitted = plan.admit(&mut MemoryBudget::with_cap(Some(bytes as u64))).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    workspace
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_core::{Column, DataFrame};

    #[test]
    fn mismatched_mark_count_refuses_without_charging_the_budget() {
        let node = crate::parse("ema:2@(1)").unwrap();
        let capture = AnchorPlan::for_marks(&node, &[512]);
        let plan = DirectiveExecPlan::prepare(None, &node, 513, ExecMode::WithStates, capture, 0);
        let mut budget = MemoryBudget::host_default();
        assert!(matches!(plan.admit(&mut budget, Some(std::iter::empty())), Err(VolasError::Memory(_))));
        assert_eq!(budget.committed(), 0);
    }

    #[test]
    fn an_indicator_does_not_round_an_integer_literal_operand() {
        let node = crate::parse("ema:2@(9007199254740993)").unwrap();
        let df = DataFrame::from_columns(Vec::new(), Vec::new(), 2).unwrap();
        assert!(matches!(crate::exec::execute(&df, &node), Err(VolasError::Overflow(message)) if message.contains("an indicator input")));
    }

    #[test]
    fn admission_accounts_for_borrowed_columns_conversions_and_ast_shapes() {
        let df = DataFrame::new(
            vec!["close".into(), "i".into()],
            vec![Column::f64(vec![1.0]), Column::i64(vec![2])],
            None,
        )
        .unwrap();
        let bind = |expr: &str| {
            let parsed = crate::parse(expr).unwrap();
            crate::bind_frame_resolved(&parsed, &|n| df.has_column(n).then(|| n.to_string()), expr).unwrap()
        };
        let half_host = usize::try_from(volas_core::host_memory() / 24).unwrap() + 2;

        // Borrowing the operand removes its conversion from the working set.
        let ema_f64 = bind("ema:5@close");
        assert_eq!(row_storage(None, ema_f64.node(), ema_f64.continuation()).0, 24);
        assert_eq!(row_storage(Some((&df).into()), ema_f64.node(), ema_f64.continuation()).0, 16);
        assert!(DirectiveExecPlan::execution((&df).into(), &ema_f64, half_host, ExecMode::WithStates).is_ok());

        // Non-f64 operand needs an 8 B/row f64 copy plus 8 B/row output -> refused past half host RAM.
        let ema_i64 = bind("ema:5@i");
        assert_eq!(row_storage(Some((&df).into()), ema_i64.node(), ema_i64.continuation()).0, 24);
        assert!(matches!(DirectiveExecPlan::execution((&df).into(), &ema_i64, half_host, ExecMode::WithStates), Err(VolasError::Memory(_))));

        // Passthrough Data / Name, bare command, boolean and candle outputs, operators, and chains.
        assert_eq!(row_storage(Some((&df).into()), bind("close").node(), bind("close").continuation()).0, 0);
        let bare_col = crate::parse("close").unwrap();
        assert_eq!(row_storage(Some((&df).into()), bare_col.node(), bare_col.continuation()).0, 0);
        let bare_cmd = crate::parse("tr").unwrap();
        assert_eq!(row_storage(Some((&df).into()), bare_cmd.node(), bare_cmd.continuation()).0, 8);
        let style_bool = crate::parse("style.bullish@(1),(1)").unwrap();
        assert_eq!(row_storage(Some((&df).into()), style_bool.node(), style_bool.continuation()).0, 17);
        let style_f64 = crate::parse("style.doji@(1),(1),(1),(1)").unwrap();
        assert_eq!(row_storage(Some((&df).into()), style_f64.node(), style_f64.continuation()), (40, 8));
        assert_eq!(crate::exec::execute(&df, &style_f64).unwrap().dtype(), volas_core::DType::F64);
        let unary_not = crate::parse("~(1 == 1)").unwrap();
        assert_eq!(row_storage(Some((&df).into()), unary_not.node(), unary_not.continuation()).0, 17);
        let unary_neg = crate::parse("-(1)").unwrap();
        assert_eq!(row_storage(Some((&df).into()), unary_neg.node(), unary_neg.continuation()).0, 16);
        let chain = crate::parse("ma:5@(ema:5@(1))").unwrap();
        assert_eq!(row_storage(Some((&df).into()), chain.node(), chain.continuation()).0, 24);
    }

    #[test]
    fn execution_plan_refuses_huge_zero_column_frames_before_allocating() {
        let huge = DataFrame::from_columns(Vec::new(), Vec::new(), (1usize << 53) - 10).unwrap();
        for expr in ["ema:5@(1)", "ma:5@(1)", "avgprice@(1),(1),(1),(1)"] {
            let node = crate::parse(expr).unwrap();
            assert!(matches!(DirectiveExecPlan::execution((&huge).into(), &node, huge.height(), ExecMode::WithStates), Err(VolasError::Memory(_))), "{expr}");
        }
    }
}
