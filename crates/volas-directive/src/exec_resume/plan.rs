//! Admission for evaluation, carried states, and checkpoint replay.

use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan, MemoryBudget, WorkspaceSlot};
use volas_core::{Checkpoint, Result, StateWords, VolasError, dataframe::StateWordArena};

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
        let first = self.next_end(since, done).unwrap_or(usize::MAX).saturating_sub(origin);
        let ends = (first..stop).step_by(self.spacing);
        let capture = if explicit {
            AnchorPlan::for_grid(node, first, self.spacing, ends.len(), true)
        } else {
            AnchorPlan::for_periodic(node, ends.len())
        };
        debug_assert!(explicit
            || capture.framed_words <= (ends.len() as u128).saturating_mul(self.max_framed_words as u128));
        (ends, capture)
    }
}

/// The execution peak and state publications share one ledger. The mark
/// storage is allocated directly through the admitted plan.
pub struct DirectiveExecPlan {
    layout: MaterializationPlan,
    workspace: WorkspaceSlot,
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
        df: Option<Frame<'_>>, node: &Ast, rows: usize, mode: ExecMode, mut capture: AnchorPlan,
        resident: u128,
    ) -> Self {
        if let (ExecMode::ForCache { .. }, Some(df)) = (mode, df) {
            if let Some(peak) = complete_capture_peak(df, node, rows, &mut capture) {
                let output = rows as u128 * 8;
                let mut layout = MaterializationPlan::new("directive working values", rows);
                let workspace = layout.push_workspace(output, resident + peak - output);
                return Self { layout, workspace, mark_count: capture.mark_count, capture };
            }
        }
        let (peak, output) = row_storage(df, node.node(), node.continuation());
        let height = rows as u128;
        let direct_bitmap = u128::from(output == 1);
        let validity = direct_bitmap * height.div_ceil(64) * 8;
        let operator_validity = nullable_operators(node.node()) * height.div_ceil(64) * 8;
        let rolling_scratch = indicator_scratch(node.node(), rows, df.map_or(0, |frame| frame.origin()));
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
        let mut layout = MaterializationPlan::new(
            if let ExecMode::RawReplay { raw_rows } = mode {
                debug_assert!(raw_rows <= rows);
                "checkpoint raw rows"
            } else {
                "directive working values"
            },
            rows.max(count),
        );
        let chain_slots = match (mode, node.continuation()) {
            (ExecMode::Stateless, _) => 0,
            (_, Continuation::Chain(chain)) => chain.nodes.len() as u128 * size_of::<volas_core::Column>() as u128,
            _ => 0,
        };
        let gather_rows = match mode {
            ExecMode::RawReplay { .. } => rows,
            _ => df.map_or(rows, |frame| rows.min(frame.height())),
        };
        let gathered = match (mode, df, node.continuation()) {
            (ExecMode::ForCache { .. }, Some(df), Continuation::Own(cmd))
                if direct_finite_inputs(df, &super::bound(cmd)) => 0,
            _ => gather_slots(df, node.node(), mode) as u128 * gather_rows as u128 * 8,
        };
        let retained = output;
        let recurrence = recurrence_working_bytes(node.continuation(), mode);
        let transient = operands.saturating_add(chain_slots).saturating_add(gathered)
            .saturating_add(operator_validity).saturating_add(rolling_scratch)
            .saturating_add(capture_scratch).saturating_add(marks_bytes)
            .saturating_add(carried).saturating_add(capture_bytes).saturating_add(recurrence);
        let workspace = layout.push_workspace(retained, transient);
        Self { layout, workspace, mark_count: count, capture }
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
        self.layout.peak_bytes()
    }

    pub(crate) fn admit(
        self, budget: &mut MemoryBudget, marks: Option<impl ExactSizeIterator<Item = usize>>,
    ) -> Result<AdmittedDirective> {
        if marks.as_ref().is_some_and(|marks| marks.len() != self.mark_count) {
            return Err(VolasError::Memory("checkpoint marks exceed the directive plan".into()));
        }
        let mut budget = budget.scope();
        let mut admitted = self.layout.admit(&mut budget)?;
        let storage = admitted.workspace_in_state_budget(self.workspace, &mut budget)?;
        let mut rows = Vec::new();
        if let Some(marks) = marks {
            rows = storage.alloc_vec(self.mark_count, 0)?;
            rows.extend(marks);
        }
        admitted.finish();
        budget.commit();
        Ok(AdmittedDirective { marks: rows, capture: self.capture, storage })
    }

    pub(crate) fn execution(df: Frame<'_>, node: &Ast, rows: usize, mode: ExecMode) -> Result<AdmittedWorkspace> {
        Self::execution_with_resident(df, node, rows, mode, 0)
    }

    pub(crate) fn execution_with_resident(
        df: Frame<'_>, node: &Ast, rows: usize, mode: ExecMode, resident: u128,
    ) -> Result<AdmittedWorkspace> {
        Self::prepare(Some(df), node, rows, mode, AnchorPlan::default(), resident)
            .admit(&mut MemoryBudget::host_default(), None::<std::iter::Empty<usize>>)
            .map(|plan| plan.storage)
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
        // A sliced frame can retain a longer ring than the rows it can read.
        // Account for the retained state and the buffers that advance it.
        let retained = (carried_words as u128).saturating_mul(24).saturating_add(live_bytes);
        Self::prepare(Some(df), node, rows, ExecMode::WithStates, AnchorPlan::default(), retained)
            .admit(&mut MemoryBudget::host_default(), None::<std::iter::Empty<usize>>)
            .map(|plan| plan.storage)
    }

}

/// A direct float64 input can establish the seeded, allocation-free gathering path
/// before admission. Missing, converted and computed operands use the general plan.
fn complete_smoothing(df: Frame<'_>, node: &Ast, rows: usize) -> Option<(usize, usize)> {
    let Continuation::Own(cmd) = node.continuation() else { return None; };
    let cmd = super::bound(cmd);
    let super::recurrence::Codec::Smoothing(codec) = super::recurrence::codec(cmd.name, cmd.sub, cmd.args)? else { return None; };
    if rows < crate::lookback::warm_span(crate::lookback::lookback(node)).saturating_add(2) { return None; }
    if !direct_finite_inputs(df, &cmd) { return None; }
    let kernel = codec.layout().snapshot_words;
    let width = kernel + 7 + 2 * super::state::kept_from(&cmd, true);
    Some((kernel, width))
}

fn direct_inputs(df: Frame<'_>, cmd: &super::BoundCommand<'_>, accept: impl Fn(&volas_core::Column) -> bool) -> bool {
    cmd.spec.series.iter().enumerate().all(|(slot, default)| {
        let name = match crate::exec::operand(cmd.series, slot) {
            None => *default,
            Some(Node::Data(name)) => name,
            _ => return false,
        };
        df.column(name).is_ok_and(|column| column.as_f64().is_some() && accept(column))
    })
}

pub(super) fn direct_finite_inputs(df: Frame<'_>, cmd: &super::BoundCommand<'_>) -> bool {
    direct_inputs(df, cmd, |column| !column.has_nonfinite())
}

enum CaptureKernel {
    AdxFallback,
    T3Pair,
    StochRsi,
    StochMomentum,
}

/// The complete-input paths can bound the simultaneously live buffers of each
/// phase. Other input layouts use the general plan (conversion, gather, scatter).
fn complete_capture_peak(df: Frame<'_>, node: &Ast, rows: usize, capture: &mut AnchorPlan) -> Option<u128> {
    let values = rows as u128 * 8;
    let count = capture.mark_count;
    let marks = count as u128 * 8;
    if let Some((kernel, width)) = complete_smoothing(df, node, rows) {
        capture.uniform_width = Some(width);
        return Some(values + complete_smoothing_peak(count, kernel, width));
    }
    if let Continuation::Chain(chain) = node.continuation() {
        return complete_smoothing_chain_peak(df, rows, count, chain);
    }
    let Continuation::Own(cmd) = node.continuation() else { return None; };
    let cmd = super::bound(cmd);
    let owner = match (cmd.name, cmd.sub) {
        ("adx", None) => CaptureKernel::AdxFallback,
        ("apo", None) if cmd.args[2].as_usize() == 8 && cmd.args[..2].iter().all(|p| p.as_usize() > 1) => CaptureKernel::T3Pair,
        ("stochrsi", Some("k")) => CaptureKernel::StochRsi,
        ("stoch_momentum", None) => CaptureKernel::StochMomentum,
        _ => return None,
    };
    let head = crate::lookback::warm_span(crate::lookback::lookback(node));
    if rows < head.saturating_add(2) || !direct_finite_inputs(df, &cmd) { return None; }
    use volas_compute::raw::indicators::MaStage;
    use volas_numeric::scale::ScaledState;
    let kernel = match owner {
        CaptureKernel::AdxFallback => ScaledState::<3>::WORDS + 1,
        _ => super::anchor_plan::kernel_max_len(&cmd)?,
    };
    let width = usize::try_from(super::anchor_plan::framed_seeded_words(&cmd, true, kernel as u128)).ok()?;
    let framed = width as u128 * 8;
    let kernel = kernel as u128 * 8;
    let (open, seal) = checkpoint_storage(count, width);
    let raw = count as u128 * (kernel + kernel_row_bytes());
    let working = match owner {
        CaptureKernel::AdxFallback => {
            // The finite-input fallback borrows the head inputs. Its short
            // output can coexist with the resized output, before the arena opens.
            let resize = head as u128 * 8 + framed;
            resize.max(open + 3 * framed + kernel).max(seal + 3 * framed)
        }
        CaptureKernel::T3Pair => {
            if !direct_inputs(df, &cmd, |column| column.input_fact().is_bounded()) { return None; }
            let pair = super::window::averages(cmd.name, cmd.sub, cmd.args)?;
            let fast = compact_ma_capture(count, pair.fast.capture_kernel_words());
            let slow = compact_ma_capture(count, pair.slow.capture_kernel_words());
            let stages = fast + slow;
            // Both T3 passes produce their values in a single traversal. The
            // slow stage reads alongside the fast output, then subtraction
            // leaves just the result and two compact snapshot sinks.
            marks + stages + values.max(open.max(seal) + 2 * framed)
        }
        CaptureKernel::StochRsi => {
            let kernel_rsi = ScaledState::<2>::WORDS as u128 * 8;
            let rsi_raw = count as u128 * (kernel_row_bytes() + kernel_rsi.max(32));
            let suffix = cmd.args[1].as_usize() as u128 * 16;
            let rolling = values + suffix + rsi_raw + 2 * kernel_rsi;
            // The transformed arena grows from its initial four words per
            // mark while the old RSI arena is still live.
            let append_ring = values + 2 * kernel + rsi_raw + raw + count as u128 * 32;
            let framing = raw + open + 2 * kernel;
            marks + rolling.max(append_ring).max(framing).max(seal + 2 * framed)
        }
        CaptureKernel::StochMomentum => {
            let stage = MaStage::ema(cmd.args[1].as_usize());
            let stage_words = stage.state_len() as u128 * 8;
            let compact = compact_ma_capture(count, stage.capture_kernel_words());
            let stages = 4 * (count as u128 * (stage_words + kernel_row_bytes() + 8) + 2 * stage_words);
            // Both extrema and the lagging series stay live while a stage
            // scatters its short output into a full-sized allocation.
            let compute = 5 * values + stages + compact + count as u128 * (kernel_row_bytes() + 40);
            let compose = stages + 2 * raw + 2 * kernel;
            let framing = raw + open + 2 * kernel;
            marks + compute.max(compose).max(framing).max(seal + 2 * framed)
        }
    };
    capture.uniform_width = Some(width);
    Some(values + marks + working + 512)
}

fn kernel_row_bytes() -> u128 {
    size_of::<(usize, std::ops::Range<usize>)>() as u128
}

fn compact_ma_capture(count: usize, width: usize) -> u128 {
    // The previous raw word allocation may still live during an arena growth.
    (count as u128 + 2) * width as u128 * 8
        + count as u128 * (kernel_row_bytes() + 16)
        + count as u128 * width as u128 * 8
}

/// Arena live while writing, and peak while sealing or publishing it.
fn checkpoint_storage(count: usize, width: usize) -> (u128, u128) {
    let n = count as u128;
    let (open, sealed) = StateWordArena::uniform_bytes(count, width);
    let rows = n * 8;
    let handles = n * size_of::<StateWords>() as u128;
    let entries = n * size_of::<(usize, StateWords)>() as u128;
    let points = n * size_of::<Checkpoint>() as u128;
    (open + rows, (open + rows + handles)
        .max(sealed + rows + handles + entries).max(sealed + entries + points))
}

fn complete_smoothing_chain_peak(df: Frame<'_>, rows: usize, count: usize, chain: &crate::types::ChainPlan) -> Option<u128> {
    let [own] = chain.nodes.as_slice() else { return None; };
    let (kernel, child_width) = complete_smoothing(df, own, rows)?;
    let Node::Binary { left, op, right } = chain.top.as_ref() else { return None; };
    let slot = |node: &BoundNode| matches!(node, Node::Command(cmd) if cmd.args.slot == Some(0));
    let scalar = |node: &BoundNode| matches!(node, Node::Scalar(_));
    if !op.is_arithmetic() || !(slot(left) && scalar(right) || scalar(left) && slot(right)) { return None; }
    let values = rows as u128 * 8;
    let marks = count as u128 * 8;
    let width = chain.span + child_width + 2;
    let endpoints = 2 * width as u128 * 8;
    let (initial, _) = checkpoint_storage(count, 1);
    let (open, seal) = checkpoint_storage(count, width);
    let (_, child_seal) = checkpoint_storage(count, child_width);
    let (_, child_retained) = StateWordArena::uniform_bytes(count, child_width);
    let entries = count as u128 * size_of::<(usize, StateWords)>() as u128;
    let child = complete_smoothing_peak(count, kernel, child_width).max(child_seal + 2 * child_width as u128 * 8);
    let compose = initial + child_retained + entries + marks + open + endpoints;
    // The final expression creates a slot copy, the literal column and output.
    let top = 3 * values + open + endpoints;
    Some(values + marks + child.max(compose).max(top).max(seal + endpoints)
        + size_of::<volas_core::Column>() as u128 + 512)
}

fn complete_smoothing_peak(count: usize, kernel: usize, width: usize) -> u128 {
    let marks = count as u128 * size_of::<usize>() as u128;
    let raw = count as u128 * kernel as u128 * 8;
    let raw_rows = count as u128 * size_of::<(usize, std::ops::Range<usize>)>() as u128;
    let terminals = 2 * kernel as u128 * 8;
    let framed_terminals = 2 * width as u128 * 8;
    let (open, sealed) = StateWordArena::uniform_bytes(count, width);
    let states = count as u128 * size_of::<StateWords>() as u128;
    let entries = count as u128 * size_of::<(usize, StateWords)>() as u128;
    let points = count as u128 * size_of::<Checkpoint>() as u128;
    // Keep the old allocation live across a moving realloc. Phases share the
    // result values and the original marks, while the kernel marks, the open
    // arena directory and the published checkpoint table have shorter lifetimes.
    let kernel_pass = 2 * marks + raw_rows + raw + raw.saturating_sub(kernel as u128 * 8) + terminals;
    let framing = 2 * marks + raw_rows + raw + terminals + open;
    let sealing = 2 * marks + framed_terminals + (open + states).max(sealed + states + entries);
    let publication = framed_terminals + sealed + entries + points;
    // The two capacity ledgers and the output's shared header are small,
    // fixed allocations outside the data-buffer workspace.
    const HEADER_SLACK: u128 = 512;
    marks + kernel_pass.max(framing).max(sealing).max(publication) + HEADER_SLACK
}

// Gathering holds a position map and one input copy per read. Nested commands
// gather sequentially while the other live expression buffers are in row_storage.
fn gather_slots(df: Option<Frame<'_>>, node: &BoundNode, mode: ExecMode) -> usize {
    let own = |cmd: &Command<Bound>| {
        if matches!(mode, ExecMode::Stateless)
            && cmd.args.spec.history(&cmd.args) != crate::spec::History::Recursive
        {
            0
        } else {
            cmd.args.spec.series.len() + 1
        }
    };
    match node {
        Node::Command(cmd) if cmd.args.slot.is_none() => {
            own(cmd).max(cmd.series.iter().map(|child| gather_slots(df, child, mode)).max().unwrap_or(0))
        }
        Node::Name(name) if df.is_none_or(|df| !df.has_column(name)) => {
            super::as_command(node).as_deref().map_or(0, own)
        }
        Node::Unary { operand, .. } => gather_slots(df, operand, mode),
        Node::Binary { left, right, .. } => gather_slots(df, left, mode).max(gather_slots(df, right, mode)),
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

fn indicator_scratch(node: &BoundNode, rows: usize, origin: usize) -> u128 {
    match node {
        Node::Unary { operand, .. } => indicator_scratch(operand, rows, origin),
        Node::Binary { left, right, .. } => indicator_scratch(left, rows, origin).max(indicator_scratch(right, rows, origin)),
        Node::Command(cmd) if cmd.args.slot.is_none() => {
            let period_slot = match cmd.name.as_str() {
                "stoch" | "stochf" => Some(0),
                "stochrsi" => Some(1),
                _ => None,
            };
            let own = period_slot.map_or(0, |slot| cmd.args.values[slot].as_usize().min(rows) as u128 * 16);
            let composite = super::window::composite_scratch(&cmd.name, cmd.sub.as_deref(), &cmd.args.values, rows, origin);
            own.max(composite).max(cmd.series.iter().map(|child| indicator_scratch(child, rows, origin)).max().unwrap_or(0))
        }
        Node::Name(name) if matches!(name.as_str(), "apo" | "ppo" | "bias" | "dma" | "macdext") => super::as_command(node)
            .map_or(0, |cmd| super::window::composite_scratch(&cmd.name, cmd.sub.as_deref(), &cmd.args.values, rows, origin)),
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

fn command_bytes(df: Option<Frame<'_>>, cmd: &Command<Bound>) -> (u128, u128) {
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
    let out = command_output_bytes(cmd);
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
    let trima_scratch = if cmd.name == "trima"
        || trima_slots.iter().any(|&slot| cmd.args.values.get(slot).is_some_and(|arg| arg.as_usize() == 5))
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
        Node::Command(cmd) if cmd.args.slot.is_some() => (0, 0),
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
