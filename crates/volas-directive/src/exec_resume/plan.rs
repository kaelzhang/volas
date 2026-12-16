//! Admission for evaluation, carried states, and checkpoint replay.

use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan, MemoryBudget, WorkspaceSlot};
use volas_core::{Result, VolasError};

use crate::operands::Frame;
use crate::types::{Ast, Bound, BoundNode, Command, Continuation, Node, UnaryOp};

use super::anchor_plan::AnchorPlan;

const WORKING_VALUES: &str = "directive working values";

#[derive(Clone, Copy)]
pub(crate) enum ExecMode {
    WithStates,
    ForCache { anchors: bool },
    RawReplay { raw_rows: usize },
}

struct PlanInputs<'a> {
    df: Option<Frame<'a>>,
    rows: usize,
    prefix: usize,
    count: usize,
    role: &'static str,
    resident: u128,
    options: volas_compute::IndicatorOptions,
    peak: u128,
    output: u128,
    validity: u128,
    operator_validity: u128,
    rolling_scratch: u128,
    capture_bytes: u128,
    marks_bytes: u128,
    column_owners: u128,
}

/// Periodic capture starts after the seed, on an absolute grid. Its spacing
/// scales with the largest framed state, bounding total snapshot words by rows.
#[derive(Clone, Copy)]
pub(crate) struct AnchorSchedule {
    first_seeded_row: usize,
    pub(crate) spacing: usize,
}

impl AnchorSchedule {
    pub(crate) fn new(node: &Ast) -> Self {
        let words = super::anchor_plan::max_seeded_words(node);
        let recursive = crate::lookback::history(node).recursive();
        let first_seeded_row = if recursive { crate::lookback::lookback(node).saturating_add(1) } else { 1 };
        let max_framed_words = usize::try_from(words).unwrap_or(usize::MAX);
        let spacing = crate::live::ANCHOR_SPACING.max(max_framed_words);
        Self { first_seeded_row, spacing }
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
        self, node: &Ast, origin: usize, since: usize, done: usize, stop: usize,
    ) -> (impl ExactSizeIterator<Item = usize> + Clone, AnchorPlan) {
        let (_, ends) = self.grid(origin, since, done, stop);
        let capture = AnchorPlan::for_periodic(node, ends.len());
        (ends, capture)
    }

    pub(super) fn cache_range(
        self, df: Frame<'_>, node: &Ast, stop: usize,
    ) -> (impl ExactSizeIterator<Item = usize> + Clone, AnchorPlan) {
        let (_, periodic) = self.grid(df.origin(), df.origin(), df.origin(), stop);
        if periodic.len() == 0 && stop != 0 {
            // A covered prefix can have a checkpoint interval wider than the
            // frame. Capture the pending cut during the same evaluation.
            if let Some(end) = df.proof().and_then(|live| live.covered_compaction_capture_end(df.origin(), stop, node)) {
                return ((end..end + 1).step_by(self.spacing), AnchorPlan::for_marks(node, &[end], df.options()));
            }
        }
        let capture = AnchorPlan::for_periodic(node, periodic.len());
        (periodic, capture)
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
}

pub(crate) struct AdmittedDirective {
    pub(crate) marks: Vec<usize>,
    pub(crate) storage: AdmittedWorkspace,
}

impl DirectiveExecPlan {
    pub(crate) fn prepare(
        df: Option<Frame<'_>>, node: &Ast, rows: usize, mode: ExecMode, capture: AnchorPlan,
        resident: u128,
    ) -> Self {
        Self::prepare_for_prefix(df, node, rows, rows, mode, capture, resident)
    }

    pub(crate) fn prepare_for_prefix(
        df: Option<Frame<'_>>, node: &Ast, rows: usize, prefix: usize, mode: ExecMode, capture: AnchorPlan,
        resident: u128,
    ) -> Self {
        let (peak, output) = row_storage(df, node.node(), node.continuation());
        let height = rows as u128;
        let direct_bitmap = u128::from(output != 0);
        let validity = direct_bitmap * height.div_ceil(64) * 8;
        let operator_validity = nullable_operators(node.node()) * height.div_ceil(64) * 8;
        let options = df.map_or_else(volas_compute::IndicatorOptions::default, Frame::options);
        let own_capture = match node.continuation() {
            Continuation::Own(cmd) if super::can_carry(node, options) => {
                super::recurrence::typed_codec(&super::bound(cmd), options).ok().flatten()
                    .map(|(codec, _)| (cmd, codec))
            }
            _ => None,
        };
        let rolling_scratch = own_capture.as_ref().map_or_else(
            || indicator_scratch(df, node.node(), rows),
            |(cmd, _)| {
                cmd.series.iter().map(|operand| indicator_scratch(df, operand, rows)).max().unwrap_or(0)
            },
        );
        let count = match mode {
            ExecMode::ForCache { anchors: false } => 0,
            _ => capture.mark_count,
        };
        let capture_bytes = capture.framed_words.saturating_mul(8);
        let role = if let ExecMode::RawReplay { raw_rows } = mode {
            debug_assert!(raw_rows <= rows);
            "checkpoint raw rows"
        } else {
            WORKING_VALUES
        };
        let marks_bytes = (count as u128).saturating_mul(size_of::<usize>() as u128);
        let fixed_f64 = volas_core::BufferKind::FixedColumn {
            dtype: volas_core::DType::F64, rows, spare: 0,
            validity: volas_core::ValiditySpec::Bitmap { rows },
        };
        let column_owners = fixed_f64.vec_column_owner_bytes().unwrap_or(0);
        let inputs = PlanInputs {
            df, rows, prefix, count, role, resident, options, peak, output,
            validity, operator_validity, rolling_scratch, capture_bytes, marks_bytes, column_owners,
        };
        if let Some((cmd, codec)) = own_capture.filter(|_| !matches!(mode, ExecMode::RawReplay { .. })) {
            return Self::prepare_own_capture(&inputs, cmd, &codec);
        }
        if let Continuation::Chain(chain) = node.continuation() {
            if matches!(mode, ExecMode::ForCache { .. } | ExecMode::WithStates)
                && super::can_carry(node, options)
            {
                return Self::prepare_chain(&inputs, chain, &fixed_f64);
            }
        }
        Self::prepare_fallback(&inputs, node, mode, capture)
    }

    fn prepare_own_capture(
        inputs: &PlanInputs<'_>,
        cmd: &Command<Bound>,
        codec: &volas_compute::resume::IndicatorCodec,
    ) -> Self {
        let &PlanInputs {
            df, rows, prefix, count, role, resident, output,
            validity, operator_validity, rolling_scratch, capture_bytes, marks_bytes, column_owners, ..
        } = inputs;
        let height = rows as u128;
        let output = output.saturating_mul(height).saturating_add(validity);
        let (operand_peak, retained_per_row) = command_input_bytes(df, cmd, true);
        let retained = retained_per_row.saturating_mul(height);
        let covered = codec.retention_policy() == volas_compute::resume::RetentionPolicy::CoveredPrefix;
        let words = |rows| {
            if covered { 0 } else {
                codec.state_words_for_prefix(rows).map_or(u128::MAX, |words| words as u128 * 8)
            }
        };
        let terminal = words(prefix);
        let before = words(prefix.saturating_sub(1));
        let raw_points = volas_compute::resume::KernelPoints::uniform_capture_bytes(count, 0)
            .saturating_add(capture_bytes.saturating_sub(count as u128 * 8));
        let activity = codec.planning_scratch_bytes(rows, prefix).unwrap_or(u128::MAX);
        let terminal_pair = terminal.saturating_add(before);
        // The typed pass writes validity directly into the admitted column.
        // Its column owner is also live while endpoints and marks are framed
        // and published.
        let capture = terminal_pair
            .saturating_add(raw_points).saturating_add(activity)
            .saturating_add(32 * size_of::<usize>() as u128);
        let framed = terminal_pair.saturating_add(16);
        let fixed_width = (!covered).then(|| codec.state_words_for_prefix(prefix).ok()).flatten().and_then(|words| words.checked_add(1))
            .filter(|&width| codec.state_words_for_prefix(0).ok() == Some(width - 1));
        let (build, seal, retained_words) = if let Some(width) = fixed_width {
            (super::state::FramedPoints::uniform_build_bytes(count, width),
             super::state::FramedPoints::uniform_finish_bytes(count, width),
             volas_compute::StateWordArena::uniform_bytes(count, width).1)
        } else {
            let upper = capture_bytes.saturating_add(super::state::FramedPoints::metadata_bytes(count));
            let retained = capture_bytes.saturating_add(count as u128 * volas_compute::StateWords::OWNED_HEADER_BYTES);
            (upper, upper, retained)
        };
        let framing = framed.saturating_add(raw_points.saturating_add(terminal.max(before).max(build)).max(seal))
            .saturating_add(32 * size_of::<usize>() as u128);
        let publish = framed.saturating_add(retained_words)
            .saturating_add(count as u128 * (size_of::<crate::live::Checkpoint>()
                + size_of::<(usize, volas_compute::StateWords)>()) as u128)
            .saturating_add(crate::live::Checkpoint::binding_storage_for_batch(count))
            .saturating_add(2 * volas_compute::StateWords::OWNED_HEADER_BYTES);
        let typed_peak = operand_peak.max(retained_per_row.saturating_add(8));
        let operands = typed_peak.saturating_mul(height).saturating_sub(retained).saturating_add(rolling_scratch)
            .saturating_add(operator_validity).saturating_sub(output);
        let transient = capture.max(framing).max(publish).saturating_add(column_owners).max(operands)
            .saturating_add(retained).saturating_add(marks_bytes).saturating_add(resident)
            .saturating_add(3 * AdmittedWorkspace::owner_bytes());
        Self { role, rows: rows.max(count), output, transient, mark_count: count }
    }

    fn prepare_chain(
        inputs: &PlanInputs<'_>,
        chain: &crate::types::ChainPlan,
        fixed_f64: &volas_core::BufferKind,
    ) -> Self {
        let &PlanInputs {
            df, rows, prefix, count, role, resident, options, output,
            validity, operator_validity, marks_bytes, column_owners, ..
        } = inputs;
        let height = rows as u128;
        let slots = chain.nodes.len() as u128 * size_of::<volas_core::Column>() as u128;
        let base = resident.saturating_add(marks_bytes).saturating_add(slots)
            .saturating_add(3 * AdmittedWorkspace::owner_bytes());
        let one_word = size_of::<f64>() as u128;
        let mut endpoints = 2 * one_word;
        let mut points = count as u128 * one_word;
        let metadata = super::state::FramedPoints::metadata_bytes(count);
        let mut columns = 0u128;
        let mut working = base;
        for stage in &chain.nodes {
            let stage_capture = AnchorPlan::for_periodic(stage, count);
            let retained = base.saturating_add(columns).saturating_add(points).saturating_add(metadata);
            let live = retained.saturating_add(endpoints);
            let stage_plan = Self::prepare_for_prefix(df, stage, rows, prefix, ExecMode::WithStates, stage_capture, live);
            working = working.max(stage_plan.peak_bytes());
            let output_bytes = fixed_f64.bytes().saturating_add(column_owners);
            columns = columns.saturating_add(output_bytes);
            let math_words = super::anchor_plan::terminal_words(stage, prefix, options);
            let tail_words = super::state::chain_output_words(chain.span.min(rows)).unwrap_or(usize::MAX) as u128 + 2;
            let added = math_words.saturating_add(tail_words).saturating_mul(one_word);
            let previous_endpoint = endpoints / 2;
            endpoints = endpoints.saturating_add(added.saturating_mul(2));
            let next_points = points.saturating_add(stage_capture.framed_words.saturating_mul(one_word))
                .saturating_add((count as u128).saturating_mul(tail_words).saturating_mul(one_word));
            // The endpoints grow in sequence. At most one old allocation
            // coexists with the two new endpoint buffers.
            let framing = retained.saturating_add(output_bytes).saturating_add(endpoints)
                .saturating_add(previous_endpoint)
                .saturating_add(stage_capture.peak_bytes).saturating_add(next_points)
                .saturating_add(metadata).saturating_add(marks_bytes);
            working = working.max(framing);
            points = next_points;
        }
        let live = base.saturating_add(columns).saturating_add(endpoints)
            .saturating_add(points).saturating_add(metadata);
        let output = output.saturating_mul(height).saturating_add(validity);
        let (top, _) = node_bytes(df, &chain.top);
        let top = live.saturating_add(top.saturating_mul(height))
            .saturating_add(operator_validity).saturating_add(validity)
            .saturating_add(3 * column_owners)
            .saturating_add(indicator_scratch(df, &chain.top, rows));
        let publish = live.saturating_add(output).saturating_add(2 * volas_compute::StateWords::OWNED_HEADER_BYTES)
            .saturating_add(crate::live::Checkpoint::binding_storage_for_batch(count))
            .saturating_add((count as u128).saturating_mul(size_of::<crate::live::Checkpoint>() as u128));
        let transient = working.max(top).max(publish).saturating_sub(output);
        Self { role, rows: rows.max(count), output, transient, mark_count: count }
    }

    fn prepare_fallback(
        inputs: &PlanInputs<'_>,
        node: &Ast,
        mode: ExecMode,
        capture: AnchorPlan,
    ) -> Self {
        let &PlanInputs {
            rows, prefix, count, role, resident, options, peak, output,
            validity, operator_validity, rolling_scratch, capture_bytes, marks_bytes, ..
        } = inputs;
        let height = rows as u128;
        let carried = super::anchor_plan::terminal_bytes(node, prefix, options);
        let terminal_proof = if matches!(mode, ExecMode::RawReplay { .. }) && rows != 0 {
            super::history::terminal_proof_bytes()
        } else {
            0
        };
        let anchor_proof = crate::live::Checkpoint::binding_storage_for_batch(count);
        let capture_scratch = capture.peak_bytes.saturating_sub(capture_bytes.saturating_add(marks_bytes));
        let operands = peak.saturating_sub(output).saturating_mul(height).saturating_add(resident);
        let output = output.saturating_mul(height).saturating_add(validity);
        let chain_slots = match node.continuation() {
            Continuation::Chain(chain) => {
                chain.nodes.len() as u128 * size_of::<volas_core::Column>() as u128
            }
            _ => 0,
        };
        let recurrence = typed_working_bytes(node.continuation(), options, rows, prefix);
        let transient = operands.saturating_add(chain_slots)
            .saturating_add(operator_validity).saturating_add(rolling_scratch)
            .saturating_add(capture_scratch).saturating_add(marks_bytes)
            .saturating_add(carried).saturating_add(capture_bytes).saturating_add(recurrence)
            .saturating_add(anchor_proof).saturating_add(terminal_proof);
        Self { role, rows: rows.max(count), output, transient, mark_count: count }
    }

    /// Check the combined value buffers for expressions over a virtual frame.
    /// Each literal can fit individually even when the expression cannot.
    pub(crate) fn check_unbacked_values(frame: Frame<'_>, node: &Ast) -> Result<()> {
        let (peak, output) = row_storage(Some(frame), node.node(), node.continuation());
        // An all-virtual input can have no column allocation to establish its
        // extent. Admit the literal input and the generated result together.
        let literal_input = super::as_command(node.node()).is_some_and(|cmd| {
            cmd.args.spec.read_slots_range().any(|slot| crate::operands::repeated_literal(&cmd.series, slot).is_some())
        });
        let values = peak.max(output + u128::from(literal_input) * size_of::<f64>() as u128);
        let rows = frame.height();
        frame.sub_budget(rows)?.check_transient(rows, values.saturating_mul(rows as u128), WORKING_VALUES)
    }

    /// Storage incurred by playing the retained prefix, before adding any
    /// backing columns to the caller's materialization budget.
    pub fn raw_replay_working_plan(node: &Ast, raw_rows: usize) -> Self {
        Self::prepare(None, node, raw_rows, ExecMode::RawReplay { raw_rows }, AnchorPlan::default(), 0)
    }

    /// Scheduled byte ceiling for the checkpoint allocation fixtures.
    #[cfg(test)]
    pub(crate) fn periodic_capture_peak(
        df: &volas_core::DataFrame,
        node: &Ast,
        budget: &mut MemoryBudget,
    ) -> u128 {
        crate::bind::bind_for_execution(df, node).map_or(u128::MAX, |node| {
            let ws = budget.workspace("directive plan");
            let peak = super::states::scheduled_plan(Frame::new(df, &ws), &node, true)
                .0
                .peak_bytes();
            peak
        })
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
            return Err(VolasError::Value("checkpoint marks do not match the directive plan".into()));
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
        Ok(AdmittedDirective { marks: rows, storage })
    }

    #[cfg(test)]
    pub(crate) fn execution(
        df: &volas_core::DataFrame, node: &Ast, rows: usize, options: volas_compute::IndicatorOptions, mode: ExecMode,
    ) -> Result<AdmittedWorkspace> {
        let mut budget = MemoryBudget::host_default();
        let ws = budget.workspace("directive execution");
        let frame = Frame::new(df, &ws).with_options(options);
        let mut scope = budget.scope();
        let plan = Self::prepare(Some(frame), node, rows, mode, AnchorPlan::default(), 0);
        let (layout, slot) = plan.layout(plan.transient);
        let (admitted, workspace) = layout.admit_with_conditional_workspace(&mut scope, slot)?;
        admitted.finish();
        Ok(workspace)
    }

    pub(super) fn resume_storage_in(
        df: Frame<'_>, node: &Ast, rows: usize, prefix: usize, carried_words: usize, live_bytes: u128,
        budget: &mut MemoryBudget,
    ) -> Result<AdmittedWorkspace> {
        let retained = (carried_words as u128).saturating_mul(24).saturating_add(live_bytes)
            .saturating_add(crate::live::Checkpoint::binding_storage_for_batch(1));
        Self::prepare_for_prefix(Some(df), node, rows, prefix, ExecMode::WithStates, AnchorPlan::default(), retained)
            .admit(budget, None::<std::iter::Empty<usize>>)
            .map(|plan| plan.storage)
    }

    pub(crate) fn resume_own_in(
        df: Frame<'_>, node: &Ast, state: &[f64], rows: std::ops::Range<usize>, budget: &mut MemoryBudget,
    ) -> Result<AdmittedWorkspace> {
        let (extent, bytes) = Self::resume_own_layout(df, node, state, rows);
        Self::admit_resume(extent, bytes, budget)
    }

    fn resume_own_layout(
        df: Frame<'_>, node: &Ast, state: &[f64], rows: std::ops::Range<usize>,
    ) -> (usize, u128) {
        let Continuation::Own(cmd) = node.continuation() else { unreachable!("an owned continuation"); };
        let start = super::window_start(cmd, rows.start);
        let bound_cmd = super::bound(cmd);
        let working = rows.end - start;
        let prefix = resume_prefix(node, df.options(), state, rows.len()).max(working);
        let proof = crate::live::Checkpoint::binding_storage_for_batch(1);
        let owner = AdmittedWorkspace::owner_bytes();
        let codec = super::recurrence::typed_codec(&bound_cmd, df.options());
        if let Ok(Some((codec, _))) = &codec {
            if codec.retention_policy() == volas_compute::resume::RetentionPolicy::CoveredPrefix {
                let bytes = df
                    .resident()
                    .saturating_add(proof)
                    .saturating_add(owner);
                return (working, bytes);
            }
        }
        let direct = command_input_bytes(Some(df), cmd, true).1 == 0;
        if let (true, Ok(Some((codec, _)))) = (direct, codec) {
            let output = volas_core::BufferKind::FixedColumn {
                dtype: volas_core::DType::F64, rows: rows.len(), spare: 0,
                validity: volas_core::ValiditySpec::Bitmap { rows: rows.len() },
            };
            let math = codec.peak_state_bytes_for_prefix(prefix).unwrap_or(u128::MAX);
            let terminal = codec.state_words_for_prefix(prefix).map_or(u128::MAX, |width| (width as u128 + 1) * 8);
            let advance = math.saturating_add(terminal).saturating_add(rows.len() as u128).saturating_add(proof);
            let publish = terminal.saturating_add(volas_compute::StateWords::OWNED_HEADER_BYTES)
                .saturating_add(proof);
            let bytes = df.resident()
                .saturating_add(output.bytes()).saturating_add(output.vec_column_owner_bytes().unwrap_or(0))
                .saturating_add(advance.max(publish)).saturating_add(owner);
            return (working, bytes);
        }
        let plan = Self::prepare_for_prefix(
            Some(df),
            node,
            working,
            prefix,
            ExecMode::WithStates,
            AnchorPlan::default(),
            df.resident(),
        );
        let peak = plan
            .peak_bytes()
            .saturating_add(size_of::<volas_core::Column>() as u128)
            .saturating_add(owner)
            .saturating_add(proof);
        (working, peak)
    }

    pub(super) fn covered_workspace(rows: usize, resident: u128, budget: &mut MemoryBudget) -> Result<AdmittedWorkspace> {
        Self::admit_resume(rows, resident.saturating_add(AdmittedWorkspace::owner_bytes()), budget)
    }

    fn admit_resume(rows: usize, bytes: u128, budget: &mut MemoryBudget) -> Result<AdmittedWorkspace> {
        let mut plan = MaterializationPlan::new("directive continuation", rows);
        let slot = plan.push_workspace(0, bytes);
        let (plan, workspace) = budget.transient(|scope| plan.admit_with_conditional_workspace(scope, slot))?;
        plan.finish();
        Ok(workspace.with_resident(AdmittedWorkspace::owner_bytes()))
    }

    pub(crate) fn resume_chain_in(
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
        let working = held.saturating_add(rows.len());
        let column_bytes = |rows| {
            let output = volas_core::BufferKind::FixedColumn {
                dtype: volas_core::DType::F64, rows, spare: 0,
                validity: volas_core::ValiditySpec::Bitmap { rows },
            };
            output.bytes().saturating_add(output.vec_column_owner_bytes().expect("fixed chain stage"))
        };
        let working_bytes = column_bytes(working);
        let added = column_bytes(rows.len());
        let mut slice = MaterializationPlan::new("directive continuation inputs", working);
        df.plan_owned_slice(rows.start - held, rows.end, &mut slice);
        let column = size_of::<volas_core::Column>() as u128;
        let slice_owners = (df.data().width() as u128 + 1).saturating_mul(column)
            .saturating_add(size_of::<volas_core::Index>() as u128);
        let proof = crate::live::Checkpoint::binding_storage_for_batch(1);
        let mut live = df.resident().saturating_add(proof).saturating_add(slice.peak_bytes())
            .saturating_add(slice_owners).saturating_add((chain.nodes.len() as u128).saturating_mul(column));
        let next_span = span.saturating_add(rows.len()).min(chain.span);
        let added_words = super::state::chain_output_words(next_span.saturating_sub(span))
            .map_or(u128::MAX, |words| words as u128);
        let mut next = (size_of_val(state) as u128)
            .saturating_add(added_words.saturating_mul(chain.nodes.len() as u128).saturating_mul(8));
        let mut peak = live;
        let mut at = 1;
        for own in &chain.nodes {
            let Some((saved, _)) = super::state::chain_node(state, &mut at, span) else { break; };
            let Continuation::Own(cmd) = own.continuation() else { break; };
            let start = (rows.start - held) + super::window_start(cmd, held);
            let prefix = resume_prefix(own, df.options(), saved, rows.len()).max(rows.end - start);
            if let Ok(Some((codec, _))) = super::recurrence::typed_codec(&super::bound(cmd), df.options()) {
                if codec.retention_policy() == volas_compute::resume::RetentionPolicy::Fixed {
                    let width = codec.state_words_for_prefix(prefix).unwrap_or(usize::MAX).saturating_add(1);
                    next = next.saturating_add((width.saturating_sub(saved.len()) as u128).saturating_mul(8));
                }
            }
            let run = Self::prepare_for_prefix(Some(df), own, rows.end - start, prefix, ExecMode::WithStates,
                AnchorPlan::default(), 0).peak_bytes();
            let handoff = added.saturating_add(working_bytes).saturating_add(column);
            peak = peak.max(live.saturating_add(next).saturating_add(run.max(handoff)));
            live = live.saturating_add(working_bytes).saturating_add(column);
        }
        let (top, _) = node_bytes(Some(df), &chain.top);
        peak = peak.max(live.saturating_add(next).saturating_add(top.saturating_mul(working as u128))
            .saturating_add(column.saturating_mul(2)));
        (working, peak.saturating_add(AdmittedWorkspace::owner_bytes()))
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

mod retention;
use retention::*;

#[cfg(test)]
pub(crate) fn test_workspace(bytes: usize) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("test directive workspace", 1);
    let slot = plan.push_workspace(0, bytes as u128);
    let mut budget = MemoryBudget::with_cap(Some(bytes as u64));
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    scope.commit();
    workspace
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_core::{Column, DataFrame};

    #[test]
    fn mismatched_mark_count_refuses_without_charging_the_budget() {
        let node = crate::parse("ema:2@(1)").unwrap();
        let capture = AnchorPlan::for_marks(&node, &[512], Default::default());
        let plan = DirectiveExecPlan::prepare(None, &node, 513, ExecMode::WithStates, capture, 0);
        let mut budget = MemoryBudget::host_default();
        assert!(matches!(plan.admit(&mut budget, Some(std::iter::empty())), Err(VolasError::Value(_))));
        assert_eq!(budget.committed(), 0);
    }

    #[test]
    fn an_indicator_does_not_round_an_integer_literal_operand() {
        let node = crate::parse("ema:2@(9007199254740993)").unwrap();
        let df = DataFrame::from_columns(Vec::new(), Vec::new(), 2).unwrap();
        assert!(matches!(crate::exec::execute(&df, &node, volas_compute::IndicatorOptions::default()), Err(VolasError::PrecisionLoss(_))));
    }

    #[test]
    fn admission_accounts_for_borrowed_typed_columns_and_ast_shapes() {
        let df = DataFrame::new(
            vec!["close".into(), "i".into()],
            vec![Column::f64(vec![1.0]), Column::i64(vec![2])],
            None,
        )
        .unwrap();
        let bind = |expr: &str| {
            let parsed = crate::parse(expr).unwrap();
            crate::bind_frame_resolved(&parsed, &|n| df.has_column(n).then(|| n.to_string())).unwrap()
        };
        let ema_f64 = bind("ema:5@close");
        let ema_i64 = bind("ema:5@i");

        let ws = MemoryBudget::host_default().workspace("test");
        let df_frame = Frame::new(&df, &ws);
        // The typed kernel prices its own recurrence scratch. Operand and
        // output prices no longer include a second recurrence work vector.
        assert_eq!(row_storage(None, ema_f64.node(), ema_f64.continuation()).0, 8);
        assert_eq!(row_storage(Some(df_frame), ema_f64.node(), ema_f64.continuation()).0, 8);
        assert_eq!(row_storage(Some(df_frame), ema_i64.node(), ema_i64.continuation()).0, 8);
        let rows = 1024;
        let make_plan = |node: &Ast| {
            DirectiveExecPlan::prepare(Some(df_frame), node, rows,
            ExecMode::WithStates, AnchorPlan::default(), 0)
        };
        let f64_plan = make_plan(&ema_f64);
        let i64_plan = make_plan(&ema_i64);
        assert_eq!(i64_plan.peak_bytes(), f64_plan.peak_bytes());
        let cap = u64::try_from(f64_plan.peak_bytes()).unwrap();
        for node in [&ema_f64, &ema_i64] {
            assert!(make_plan(node).admit(&mut MemoryBudget::with_cap(Some(cap)), None::<std::iter::Empty<usize>>).is_ok());
            assert!(matches!(make_plan(node).admit(&mut MemoryBudget::with_cap(Some(cap - 1)), None::<std::iter::Empty<usize>>),
                Err(VolasError::Memory(_))));
        }

        // Passthrough Data / Name, bare command, boolean and candle outputs, operators, and chains.
        assert_eq!(row_storage(Some(df_frame), bind("close").node(), bind("close").continuation()).0, 0);
        let bare_col = crate::parse("close").unwrap();
        assert_eq!(row_storage(Some(df_frame), bare_col.node(), bare_col.continuation()).0, 0);
        let bare_cmd = crate::parse("tr").unwrap();
        assert_eq!(row_storage(Some(df_frame), bare_cmd.node(), bare_cmd.continuation()).0, 8);
        let style_bool = crate::parse("style.bullish@(1),(1)").unwrap();
        assert_eq!(row_storage(Some(df_frame), style_bool.node(), style_bool.continuation()).0, 17);
        let style_f64 = crate::parse("style.doji@(1),(1),(1),(1)").unwrap();
        assert_eq!(row_storage(Some(df_frame), style_f64.node(), style_f64.continuation()), (40, 8));
        assert_eq!(crate::exec::execute(&df, &style_f64, volas_compute::IndicatorOptions::default()).unwrap().dtype(), volas_core::DType::F64);
        let unary_not = crate::parse("~(1 == 1)").unwrap();
        assert_eq!(row_storage(Some(df_frame), unary_not.node(), unary_not.continuation()).0, 17);
        let unary_neg = crate::parse("-(1)").unwrap();
        assert_eq!(row_storage(Some(df_frame), unary_neg.node(), unary_neg.continuation()).0, 16);
        let chain = crate::parse("ma:5@(ema:5@(1))").unwrap();
        assert_eq!(row_storage(Some(df_frame), chain.node(), chain.continuation()).0, 16);
    }

    #[test]
    fn execution_plan_refuses_huge_zero_column_frames_before_allocating() {
        let huge = DataFrame::from_columns(Vec::new(), Vec::new(), (1usize << 53) - 10).unwrap();
        for expr in ["ema:5@(1)", "ma:5@(1)", "avgprice@(1),(1),(1),(1)"] {
            let node = crate::parse(expr).unwrap();
            assert!(matches!(DirectiveExecPlan::execution(&huge, &node, huge.height(), volas_compute::IndicatorOptions::default(), ExecMode::WithStates), Err(VolasError::Memory(_))), "{expr}");
        }
    }

    #[test]
    fn indicator_scratch_does_not_double_charge_kernel_adapter() {
        let options = volas_compute::IndicatorOptions::default();
        let rows = 512;
        for expr in ["ema:5@close", "cci:14", "kdj.k:9,3,3"] {
            let node = crate::parse(expr).unwrap();
            let Node::Command(cmd) = node.node() else { panic!("expected command: {expr}"); };
            let bound = super::super::bound(cmd);
            let (codec, _) = super::super::recurrence::typed_codec(&bound, options).unwrap().unwrap();
            let kernel = super::super::recurrence::kernel(&bound).unwrap().unwrap();
            let expected = codec.planning_scratch_bytes(rows, rows).unwrap()
                .saturating_add(volas_compute::metadata::indicator_scratch_bytes(&kernel, rows));
            assert_eq!(indicator_scratch(None, node.node(), rows), expected, "{expr}");
        }
    }

    #[test]
    fn resume_own_layout_saturates_on_extreme_resident_bytes() {
        let df = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])],
            None,
        )
        .unwrap();
        let parsed = crate::parse("ema:3@(close + 1)").unwrap();
        let node = crate::bind::bind_for_execution(&df, &parsed).unwrap();
        let ws = MemoryBudget::host_default().workspace("test");
        let frame = Frame::new(&df, &ws).with_resident(u128::MAX);
        let (_, peak) = DirectiveExecPlan::resume_own_layout(frame, &node, &[0.0; 4], 2..4);
        assert_eq!(peak, u128::MAX);
    }
}
