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
        df: Option<Frame<'_>>, node: &Ast, rows: usize, mode: ExecMode, capture: AnchorPlan,
        resident: u128,
    ) -> Self {
        let (peak, output) = row_storage(df, node.node(), node.continuation());
        let height = rows as u128;
        let validity = if matches!(output, 1 | 4) { height.div_ceil(64) * 8 } else { 0 };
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
        let terminal_scratch = carried / 3;
        let retained = output.saturating_add(capture_bytes).saturating_add(carried - terminal_scratch);
        let recurrence = smoothing_working_bytes(node.continuation(), mode);
        let transient = operands.saturating_add(capture_scratch).saturating_add(marks_bytes)
            .saturating_add(terminal_scratch).saturating_add(recurrence);
        let workspace = layout.push_workspace(retained, transient);
        Self { layout, workspace, mark_count: count, capture }
    }

    /// Storage incurred by playing the retained prefix, before adding any
    /// backing columns to the caller's materialization budget.
    pub fn raw_replay_working_plan(node: &Ast, raw_rows: usize) -> Self {
        Self::prepare(None, node, raw_rows, ExecMode::RawReplay { raw_rows }, AnchorPlan::default(), 0)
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
        let mut admitted = self.layout.admit(budget)?;
        let storage = admitted.workspace(self.workspace);
        let mut rows = Vec::new();
        if let Some(marks) = marks {
            rows = storage.alloc_vec(self.mark_count)?;
            rows.extend(marks);
        }
        admitted.finish();
        Ok(AdmittedDirective { marks: rows, capture: self.capture, storage })
    }

    pub(crate) fn execution(df: Frame<'_>, node: &Ast, rows: usize, mode: ExecMode) -> Result<AdmittedWorkspace> {
        Self::prepare(Some(df), node, rows, mode, AnchorPlan::default(), 0)
            .admit(&mut MemoryBudget::host_default(), None::<std::iter::Empty<usize>>)
            .map(|plan| plan.storage)
    }

    pub(super) fn resume_storage(df: Frame<'_>, node: &Ast, rows: usize, carried_words: usize) -> Result<AdmittedWorkspace> {
        // A sliced frame can retain a longer ring than the rows it can read.
        // Account for the retained state and the buffers that advance it.
        let retained = (carried_words as u128).saturating_mul(24);
        Self::prepare(Some(df), node, rows, ExecMode::WithStates, AnchorPlan::default(), retained)
            .admit(&mut MemoryBudget::host_default(), None::<std::iter::Empty<usize>>)
            .map(|plan| plan.storage)
    }
}

fn smoothing_working_bytes(continuation: &Continuation, mode: ExecMode) -> u128 {
    match continuation {
        Continuation::None => 0,
        Continuation::Own(cmd) => {
            let cmd = super::bound(cmd);
            super::smoothing::codec(cmd.name, cmd.sub, cmd.args).map_or(0, |codec| {
                let layout = codec.layout();
                let undo = if matches!(mode, ExecMode::Stateless) { 0 } else { layout.undo_bytes };
                let cache = if matches!(mode, ExecMode::ForCache { .. } | ExecMode::WithStates) {
                    3 * super::smoothing::CACHE_SLOT_BYTES
                } else {
                    0
                };
                layout.live_bytes as u128 + (undo + cache) as u128
            })
        }
        Continuation::Chain(chain) => chain.nodes.iter().fold(0u128, |bytes, node| {
            bytes.saturating_add(smoothing_working_bytes(node.continuation(), mode))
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
        // The selected row table and one temporary stage output coexist.
        "mavp" => 24,
        "stoch_momentum" => 5 * 8,
        "stoch" | "stochf" | "stochrsi" | "macdext" => 16,
        "apo" | "ppo" => 8,
        _ if recursive => 8,
        _ => 0,
    };
    (peak.max(kept.saturating_add(out).saturating_add(extra)), out)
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
        ("style", _) => 4,
        _ => 8,
    }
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

        // Passthrough Data / Name, bare command, bool/i32 commands, unary, binary, and chain shapes.
        assert_eq!(row_storage(Some((&df).into()), bind("close").node(), bind("close").continuation()).0, 0);
        let bare_col = crate::parse("close").unwrap();
        assert_eq!(row_storage(Some((&df).into()), bare_col.node(), bare_col.continuation()).0, 0);
        let bare_cmd = crate::parse("tr").unwrap();
        assert_eq!(row_storage(Some((&df).into()), bare_cmd.node(), bare_cmd.continuation()).0, 8);
        let style_bool = crate::parse("style.bullish@(1),(1)").unwrap();
        assert_eq!(row_storage(Some((&df).into()), style_bool.node(), style_bool.continuation()).0, 17);
        let style_i32 = crate::parse("style.doji@(1),(1),(1),(1)").unwrap();
        assert_eq!(row_storage(Some((&df).into()), style_i32.node(), style_i32.continuation()).0, 36);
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
