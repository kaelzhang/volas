//! Capture the compute-owned state at the end of a directive prefix.

use crate::exec::operands::Operands;
use crate::operands::Frame;
use crate::types::Ast;
#[cfg(test)]
use volas_core::DataFrame;

/// The carried state of `node` as of `df`'s row `end - 1` (`end` at most the frame's
/// height): what a full computation over the rows `[0, end)` ends with, read in place
/// `None` when the directive needs its original input history for replay or a
/// finite stage cannot yet have reached its first output.
///
/// Typed kernels retain the same seed and activity used by their column pass.
#[cfg(test)]
pub fn initial_state(df: &DataFrame, node: &Ast, end: usize, options: volas_compute::IndicatorOptions) -> volas_core::Result<Option<Vec<f64>>> {
    let node = crate::bind::bind_for_execution(df, node)?;
    let storage = super::plan::DirectiveExecPlan::execution(
        df,
        &node,
        end.min(df.height()),
        options,
        super::plan::ExecMode::WithStates,
    )?;
    initial_state_in(Frame::new(df, &storage).with_options(options), &node, end)
}

#[cfg(test)]
pub(crate) fn initial_state_in(df: Frame<'_>, node: &Ast, end: usize) -> volas_core::Result<Option<Vec<f64>>> {
    let end = end.min(df.height());
    let unmet = |cmd: &crate::types::Command<crate::types::Bound>| {
        let args = &cmd.args;
        args.spec.history(args) != crate::spec::History::Recursive
            && end <= args.spec.lookback_of(args)
    };
    let ready = match node.continuation() {
        crate::types::Continuation::Own(cmd) => !unmet(cmd),
        crate::types::Continuation::Chain(chain) => !chain.nodes.iter().any(|stage| {
            matches!(stage.continuation(), crate::types::Continuation::Own(cmd) if unmet(cmd))
        }),
        crate::types::Continuation::None => false,
    };
    if !ready {
        crate::exec::validate_clocks(df, node.node())?;
        return Ok(None);
    }
    capture_prefix(df, node, end)
}

/// An explicit checkpoint can preserve a bounded finite seed during warm-up.
pub(crate) fn capture_prefix(df: Frame<'_>, node: &Ast, end: usize) -> volas_core::Result<Option<Vec<f64>>> {
    crate::exec::validate_clocks(df, node.node())?;
    let end = end.min(df.height());
    if end == 0 || !super::states::can_carry_prefix(node, df.options(), Some(end)) { return Ok(None); }
    let plan = super::plan::DirectiveExecPlan::prepare(
        Some(df),
        node,
        end,
        super::plan::ExecMode::WithStates,
        super::anchor_plan::AnchorPlan::default(),
        0,
    );
    df.storage().check(end, plan.peak_bytes())?;
    if super::chain::chained(node) {
        return super::chain::capture(df, node, end);
    }
    let crate::types::Continuation::Own(cmd) = node.continuation() else { return Ok(None); };
    let cmd = super::bound(cmd);
    let ops = Operands::rows(df, cmd.series, 0, end);
    if super::state::obs_window::is_obs_window(&cmd) {
        return super::state::obs_window::capture_endpoint(&ops, &cmd);
    }
    super::recurrence::typed_capture(&ops, &cmd)
}
