//! Cases that supply explicit continuation records or forced capture schedules.

mod anchor_admission;
mod anchor_allocations;
mod cache_continuation_storage;
mod cache_peak;
mod cache_step_transactions;
mod cached_exec_admission;
mod chain_data_slots;
mod chain_matrix;
mod checkpoint_capture;
mod composed_ma_and_chain_edges;
mod continuation_edges;
mod directive_workspace;
mod fma_paths;
mod history_matrix;
mod live_credit_lifecycle;
mod live_frame_invariants;
mod live_history_and_binding;
mod malformed_states;
mod mutation_cases;
mod na_model_continuation;
mod replay;
mod replay_allocation;
mod replay_retained_history;
mod resume_edges;
mod resume_matrix;
mod short_states;
mod truncated_head;
mod typed_step;
mod working_set;

use crate::bind::bind_for_execution;
use crate::exec_resume::{history, plan::DirectiveExecPlan, states};
use crate::live::Checkpoint;
use crate::operands::Frame;
use crate::Ast;
use volas_compute::IndicatorOptions;
use volas_core::{Column, DataFrame, MemoryBudget, Result};

/// Supply an explicit periodic capture schedule, including for finite kernels
/// whose live cache installations do not ordinarily retain periodic marks.
pub(crate) struct PeriodicCapture<'a> {
    data: &'a DataFrame,
    node: &'a Ast,
    options: IndicatorOptions,
}

impl<'a> PeriodicCapture<'a> {
    pub(crate) fn new(data: &'a DataFrame, node: &'a Ast, options: IndicatorOptions) -> Self {
        Self { data, node, options }
    }

    pub(crate) fn run(&self, budget: &mut MemoryBudget) -> Result<states::WithCheckpoints> {
        let node = bind_for_execution(self.data, self.node)?;
        let workspace = budget.workspace("periodic checkpoint capture");
        let frame = Frame::new(self.data, &workspace).with_options(self.options);
        if self.data.width() == 0 {
            crate::exec::validate_clocks(frame.data(), frame.options(), node.node())?;
            DirectiveExecPlan::check_unbacked_values(frame, &node)?;
        }
        states::cache_pass_in_budget(frame, &node, 0, (true, 0), budget, |frame, after, before| {
            let (after, before) = states::freeze_endpoints(frame, after, before)?;
            Ok([after, before])
        })
    }
}

/// Run the replay and sealing owners with a detached record supplied by the case.
pub(crate) struct CarriedReplay<'a> {
    data: &'a DataFrame,
    node: &'a Ast,
    point: &'a Checkpoint,
}

impl<'a> CarriedReplay<'a> {
    pub(crate) fn new(data: &'a DataFrame, node: &'a Ast, point: &'a Checkpoint) -> Self {
        Self { data, node, point }
    }

    pub(crate) fn through(
        &self, end: usize, since: usize, budget: &mut MemoryBudget,
    ) -> Result<Option<(Column, Checkpoint)>> {
        let node = bind_for_execution(self.data, self.node)?;
        let workspace = budget.workspace("carried checkpoint replay");
        let frame = Frame::new(self.data, &workspace).with_options(self.point.binding().options);
        let record = history::checkpoint_bytes(self.point);
        let (stateful, raw) = if self.point.state.is_some() { (record, 0) } else { (0, record) };
        let Some((values, next)) = history::replay_in(frame.with_resident(stateful), &node, self.point, end, since)?
        else { return Ok(None); };
        let point = history::retain_checkpoint(frame.with_resident(values.allocated_bytes() + raw), &node, next, end)?;
        Ok(Some((values, point)))
    }
}

/// The matrix also exercises standalone raw history for directives whose live
/// cache can rebuild without retaining a boundary.
fn capture_prefix(
    data: &DataFrame, node: &Ast, end: usize, options: IndicatorOptions,
) -> Result<Option<Checkpoint>> {
    if let Some(point) = crate::session_fixtures::capture(data, node, end, options)? {
        return Ok(Some(point));
    }
    let node = bind_for_execution(data, node)?;
    if end == 0 || end > data.height() || matches!(node.continuation(), crate::Continuation::None) {
        return Ok(None);
    }
    let budget = MemoryBudget::host_default();
    let workspace = budget.workspace("raw prefix fixture");
    let frame = Frame::new(data, &workspace).with_options(options);
    let Some(point) = history::checkpoint_in(frame, &node, None, end, true)? else {
        return Ok(None);
    };
    history::retain_checkpoint(frame, &node, point, end).map(Some)
}

#[allow(dead_code)]
pub(crate) fn advance_cached_session(
    df: &mut crate::LiveFrame, input: Option<&crate::LiveFrame>, name: &str, node: &Ast, position: (usize, usize),
) -> Result<Option<f64>> {
    crate::frame_runtime::advance_cached_fixture(df, name, node, position, input, &mut MemoryBudget::host_default()).map(|value| value.map(|value| {
        match value {
            volas_core::Scalar::F64(value) => value,
            volas_core::Scalar::Bool(value) => f64::from(value),
            volas_core::Scalar::I64(value) => value as f64,
            volas_core::Scalar::I32(value) => f64::from(value),
            volas_core::Scalar::F32(value) => f64::from(value),
            volas_core::Scalar::NA(_) => f64::NAN,
        }
    }))
}
