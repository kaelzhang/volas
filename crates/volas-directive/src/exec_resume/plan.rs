//! Admission for evaluation, carried states, and checkpoint replay.

use volas_core::materialization::{AdmittedWorkspace, BudgetScope, MaterializationPlan, MemoryBudget, WorkspaceSlot};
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
        self.range(node, df.origin(), df.origin(), df.origin(), stop)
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
        let stateless = matches!(mode, ExecMode::Stateless);
        let direct_bitmap = u128::from(output != 0 && !stateless);
        let validity = direct_bitmap * height.div_ceil(64) * 8;
        let operator_validity = if stateless { 0 } else { nullable_operators(node.node()) * height.div_ceil(64) * 8 };
        let options = df.map_or_else(volas_compute::IndicatorOptions::default, Frame::options);
        let own_capture = match node.continuation() {
            Continuation::Own(cmd) if !stateless && super::can_carry(node, options) => {
                super::recurrence::typed_codec(&super::bound(cmd), options).ok().flatten()
                    .map(|(codec, _)| (cmd, codec))
            }
            _ => None,
        };
        let rolling_scratch = own_capture.as_ref().map_or_else(
            || {
                if stateless { 0 } else { indicator_scratch(df, node.node(), rows) }
            },
            |(cmd, _)| {
                cmd.series.iter().map(|operand| indicator_scratch(df, operand, rows)).max().unwrap_or(0)
            },
        );
        let count = match mode {
            ExecMode::ForCache { anchors: false } | ExecMode::Stateless => 0,
            _ => capture.mark_count,
        };
        let capture_bytes = capture.framed_words.saturating_mul(8);
        let role = if let ExecMode::RawReplay { raw_rows } = mode {
            debug_assert!(raw_rows <= rows);
            "checkpoint raw rows"
        } else {
            "directive working values"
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
        Self::prepare_stateless_or_fallback(&inputs, node, mode, capture)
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
        let raw_points = volas_compute::resume::KernelPoints::uniform_capture_bytes(count, 0).0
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
        // The bound tree owns both the root command and its boxed continuation.
        let command_bytes = size_of::<Command<Bound>>() as u128 + 2 * (
            size_of_val(cmd.args.values.as_ref()) + cmd.name.len()
                + cmd.sub.as_ref().map_or(0, String::len)
        ) as u128;
        let transient = capture.max(framing).max(publish).saturating_add(column_owners).max(operands)
            .saturating_add(retained).saturating_add(marks_bytes).saturating_add(resident)
            .saturating_add(command_bytes)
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
            let math_words = super::anchor_plan::terminal_bytes(stage, prefix, options) / 24;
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

    fn prepare_stateless_or_fallback(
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
        let carried = match mode {
            ExecMode::Stateless => 0,
            ExecMode::WithStates | ExecMode::ForCache { .. } | ExecMode::RawReplay { .. } => {
                super::anchor_plan::terminal_bytes(node, prefix, options)
            }
        };
        let terminal_proof = if matches!(mode, ExecMode::RawReplay { .. }) && rows != 0 {
            super::history::terminal_proof_bytes()
        } else {
            0
        };
        let anchor_proof = crate::live::Checkpoint::binding_storage_for_batch(count);
        let capture_scratch = capture.peak_bytes.saturating_sub(capture_bytes.saturating_add(marks_bytes));
        let operands = peak.saturating_sub(output).saturating_mul(height).saturating_add(resident);
        let output = output.saturating_mul(height).saturating_add(validity);
        let chain_slots = match (mode, node.continuation()) {
            (ExecMode::Stateless, _) => 0,
            (_, Continuation::Chain(chain)) => {
                chain.nodes.len() as u128 * size_of::<volas_core::Column>() as u128
            }
            _ => 0,
        };
        let recurrence = if matches!(mode, ExecMode::Stateless) {
            0
        } else {
            typed_working_bytes(node.continuation(), options, rows, prefix)
        };
        let transient = operands.saturating_add(chain_slots)
            .saturating_add(operator_validity).saturating_add(rolling_scratch)
            .saturating_add(capture_scratch).saturating_add(marks_bytes)
            .saturating_add(carried).saturating_add(capture_bytes).saturating_add(recurrence)
            .saturating_add(anchor_proof).saturating_add(terminal_proof);
        Self { role, rows: rows.max(count), output, transient, mark_count: count }
    }

    /// Storage incurred by playing the retained prefix, before adding any
    /// backing columns to the caller's materialization budget.
    pub fn raw_replay_working_plan(node: &Ast, raw_rows: usize) -> Self {
        Self::prepare(None, node, raw_rows, ExecMode::RawReplay { raw_rows }, AnchorPlan::default(), 0)
    }

    /// Byte ceiling used by explicit checkpoint capture for this frame.
    #[doc(hidden)]
    pub fn checkpoint_capture_peak(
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
        Ok(AdmittedDirective { marks: rows, storage })
    }

    pub(crate) fn admit_replay(
        self, frame: Frame<'_>, marks: Option<impl ExactSizeIterator<Item = usize>>,
    ) -> Result<AdmittedDirective> {
        let storage = frame.storage();
        if marks.as_ref().is_some_and(|marks| marks.len() != self.mark_count) {
            return Err(VolasError::Memory("checkpoint marks exceed the directive plan".into()));
        }
        storage.check(self.rows, self.peak_bytes())?;
        let mut rows = Vec::new();
        if let Some(marks) = marks {
            rows = storage.alloc_vec(self.mark_count, 0)?;
            rows.extend(marks);
        }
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
        let workspace = Self::execution_with_resident_in(frame, node, rows, mode, 0, &mut scope)?;
        scope.commit();
        Ok(workspace)
    }

    pub(crate) fn execution_with_resident_in(
        df: Frame<'_>,
        node: &Ast,
        rows: usize,
        mode: ExecMode,
        resident: u128,
        scope: &mut BudgetScope<'_>,
    ) -> Result<AdmittedWorkspace> {
        let plan = Self::prepare(Some(df), node, rows, mode, AnchorPlan::default(), resident);
        let (layout, slot) = plan.layout(plan.transient);
        let (admitted, workspace) = layout.admit_with_conditional_workspace(scope, slot)?;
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
                    .saturating_add(size_of_val(state) as u128)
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
            let bytes = df.resident().saturating_add(size_of_val(state) as u128)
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
            df.resident().saturating_add(size_of_val(state) as u128),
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
        let working = held + rows.len();
        let column_bytes = |rows| {
            let output = volas_core::BufferKind::FixedColumn {
                dtype: volas_core::DType::F64, rows, spare: 0,
                validity: volas_core::ValiditySpec::Bitmap { rows },
            };
            output.bytes() + output.vec_column_owner_bytes().expect("fixed chain stage")
        };
        let working_bytes = column_bytes(working);
        let added = column_bytes(rows.len());
        let mut slice = MaterializationPlan::new("directive continuation inputs", working);
        df.plan_owned_slice(rows.start - held, rows.end, &mut slice);
        let column = size_of::<volas_core::Column>() as u128;
        let slice_owners = (df.data().width() as u128 + 1) * column + size_of::<volas_core::Index>() as u128;
        let proof = crate::live::Checkpoint::binding_storage_for_batch(1);
        let mut live = df.resident() + proof + slice.peak_bytes() + size_of_val(state) as u128
            + slice_owners + chain.nodes.len() as u128 * column;
        let next_span = span.saturating_add(rows.len()).min(chain.span);
        let mut next = size_of_val(state) as u128
            + super::state::chain_output_words(next_span.saturating_sub(span)).unwrap_or(usize::MAX) as u128
                * chain.nodes.len() as u128 * 8;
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
                    next = next.saturating_add(width.saturating_sub(saved.len()) as u128 * 8);
                }
            }
            let run = Self::prepare_for_prefix(Some(df), own, rows.end - start, prefix, ExecMode::WithStates,
                AnchorPlan::default(), 0).peak_bytes();
            let handoff = added + working_bytes + size_of_val(saved) as u128 + column;
            peak = peak.max(live + next + run.max(handoff));
            live += working_bytes + column;
        }
        let (top, _) = node_bytes(Some(df), &chain.top);
        peak = peak.max(live + next + top * working as u128 + 2 * column);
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

fn resume_prefix(node: &Ast, options: volas_compute::IndicatorOptions, state: &[f64], new_rows: usize) -> usize {
    match node.continuation() {
        Continuation::Own(cmd) => {
            let Ok(Some((codec, _))) = super::recurrence::typed_codec(&super::bound(cmd), options) else { return new_rows; };
            let Some(words) = super::state::typed_words(state) else { return new_rows; };
            codec.inspect_words(words.len(), |i| words[i]).map_or(new_rows, |cursor| {
                (cursor.next_row - cursor.history_start).saturating_add(new_rows)
            })
        }
        Continuation::Chain(chain) => {
            let mut cursor = 1;
            let span = super::state::chain_span(state).unwrap_or(0);
            chain.nodes.iter().filter_map(|own| {
                    super::state::chain_node(state, &mut cursor, span)
                .map(|(saved, _)| resume_prefix(own, options, saved, new_rows))
                }).max().unwrap_or(new_rows)
        }
        _ => new_rows,
    }
}

fn nullable_operators(node: &BoundNode) -> u128 {
    match node {
        Node::Unary { operand, .. } => 1 + nullable_operators(operand),
        Node::Binary { left, right, .. } => {
            1 + nullable_operators(left) + nullable_operators(right)
        }
        Node::Command(cmd) => cmd.series.iter().map(nullable_operators).sum(),
        _ => 0,
    }
}

fn indicator_scratch(df: Option<Frame<'_>>, node: &BoundNode, rows: usize) -> u128 {
    let recurse = |node: &BoundNode| indicator_scratch(df, node, rows);
    let own = |cmd: &Command<Bound>| {
        let options = df.map_or_else(volas_compute::IndicatorOptions::default, Frame::options);
        if crate::exec::special::window_request(&cmd.name, &cmd.args.values, options).is_some() {
            return super::workset::window_scratch(df, cmd, rows).unwrap_or(0);
        }
        let bound_cmd = super::bound(cmd);
        let codec = super::recurrence::typed_codec(&bound_cmd, options);
        let math = codec.and_then(|codec| {
                codec.map(|(codec, _)| codec.planning_scratch_bytes(rows, rows)).transpose()
            })
            .map(|bytes| bytes.unwrap_or(0)).unwrap_or(u128::MAX);
        let kernel_scratch = super::recurrence::kernel(&bound_cmd)
            .ok()
            .flatten()
            .map(|k| volas_compute::metadata::indicator_scratch_bytes(&k, rows))
            .unwrap_or_else(|| {
                let inputs = cmd.args.spec.series.len() as u128;
                let adapter = (rows as u128 + 1) * (inputs * 8 + 3 * size_of::<usize>() as u128 + 1);
                adapter.saturating_add((rows as u128).saturating_mul(40))
            });
        math.saturating_add(kernel_scratch)
    };
    match node {
        Node::Unary { op, operand } => {
            let casts = if *op == crate::types::UnaryOp::Neg {
                rows as u128 * 8 + rows.div_ceil(64) as u128 * 8
            } else { 0 };
            recurse(operand).max(casts + 512)
        }
        Node::Binary { left, right, .. } => recurse(left).max(recurse(right)).max(768),
        Node::Command(cmd) if cmd.args.slot.is_none() => {
            own(cmd).max(cmd.series.iter().map(recurse).max().unwrap_or(0))
        }
        Node::Name(name) if df.is_none_or(|frame| !frame.has_column(name)) => {
            super::as_command(node)
            .as_deref().map_or(0, own)
        }
        _ => 0,
    }
}

fn typed_working_bytes(
    continuation: &Continuation, options: volas_compute::IndicatorOptions, rows: usize, prefix: usize,
) -> u128 {
    match continuation {
        Continuation::None => 0,
        Continuation::Own(cmd) => {
            let bound = super::bound(cmd);
            super::recurrence::typed_work_bytes(&bound, options, rows, prefix)
                .map(|work| work.unwrap_or(0))
                .unwrap_or(u128::MAX)
        }
        Continuation::Chain(chain) => chain.nodes.iter().fold(0u128, |bytes, node| {
            bytes.saturating_add(typed_working_bytes(node.continuation(), options, rows, prefix))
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

fn command_input_bytes(df: Option<Frame<'_>>, cmd: &Command<Bound>, typed: bool) -> (u128, u128) {
    // A typed pass borrows physical columns. Compute prices any conversion
    // its selected value kernel needs after resolving the operands.
    let native_comparison = cmd.name == "style" && matches!(cmd.sub.as_deref(), Some("bullish" | "bearish"));
    let mut kept = 0u128;
    let mut peak = 0u128;
    for (slot, default) in cmd.args.spec.series.iter().enumerate() {
        if typed && crate::operands::repeated_literal(&cmd.series, slot).is_some() {
            continue;
        }
        let (eval_peak, retained) = match crate::exec::operand(&cmd.series, slot) {
            Some(op) if native_comparison => node_bytes(df, op),
            None if native_comparison => (0, 0),
            Some(op) => operand_bytes(df, op, typed),
            None if typed => (0, 0),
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
    let options = df.map_or_else(volas_compute::IndicatorOptions::default, Frame::options);
    let typed = super::recurrence::typed_codec(&super::bound(cmd), options)
        .is_ok_and(|codec| codec.is_some());
    let (peak, kept) = command_input_bytes(df, cmd, typed);
    let out = command_output_bytes(cmd);
    if typed {
        return (peak.max(kept.saturating_add(out)), out);
    }
    let recursive = cmd.args.spec.history(&cmd.args) == crate::spec::History::Recursive;
    let extra = if recursive { 8 } else { 0 };
    (peak.max(kept.saturating_add(out).saturating_add(extra)), out)
}

fn operand_bytes(df: Option<Frame<'_>>, op: &BoundNode, typed: bool) -> (u128, u128) {
    match op {
        Node::Scalar(_) => (8, 8),
        Node::Data(name) => {
            let copy = if typed { 0 } else { column_copy_bytes(df, name) };
            (copy, copy)
        }
        Node::Name(name) if df.is_some_and(|frame| frame.has_column(name)) => {
            let copy = if typed { 0 } else { column_copy_bytes(df, name) };
            (copy, copy)
        }
        Node::Command(cmd) if let Some(slot) = cmd.args.slot => {
            let copy = df.filter(|_| !typed).and_then(|frame| frame.try_slot(slot))
                .map_or(0, |(column, _)| {
                    if column.dtype() == volas_core::DType::F64 { 0 } else { 8
                    }
                });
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
            Ok(col) if col.dtype() != volas_core::DType::F64 => 8,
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
        assert!(matches!(plan.admit(&mut budget, Some(std::iter::empty())), Err(VolasError::Memory(_))));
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
