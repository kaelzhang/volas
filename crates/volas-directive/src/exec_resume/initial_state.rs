//! Capture the compute-owned state at the end of a directive prefix.

use crate::operands::{Frame, Operands};
use crate::types::Ast;
use volas_core::DataFrame;

/// The carried state of `node` as of `df`'s row `end - 1` (`end` at most the frame's
/// height): what a full computation over the rows `[0, end)` ends with, read in place
/// `None` when the directive needs its original input history for replay.
///
/// Typed kernels retain the same seed and activity used by their column pass.
pub fn initial_state(df: &DataFrame, node: &Ast, end: usize, options: volas_core::IndicatorOptions) -> volas_core::Result<Option<Vec<f64>>> {
    let node = crate::bind::bind_for_execution(df, node)?;
    initial_state_in(Frame::from(df).with_options(options), &node, end)
}

pub(super) fn initial_state_in(df: Frame<'_>, node: &Ast, end: usize) -> volas_core::Result<Option<Vec<f64>>> {
    crate::exec::validate_clocks(df, node.node())?;
    if !super::can_carry(node, df.options()) { return Ok(None); }
    let end = end.min(df.height());
    let storage = df.storage().is_none().then(|| {
        super::plan::DirectiveExecPlan::execution(df, node, end, super::plan::ExecMode::WithStates)
    }).transpose()?;
    let df = df.with_fallback_storage(storage.as_ref());
    if super::chain::chained(node) {
        return super::chain::capture(df, node, end, false);
    }
    let crate::types::Continuation::Own(cmd) = node.continuation() else { return Ok(None); };
    let cmd = super::bound(cmd);
    if end == 0 || super::recurrence::typed_codec(&cmd, df.options())?.is_none() {
        return Ok(None);
    }
    super::recurrence::typed_capture(&Operands::rows(df, cmd.series, 0, end), &cmd)
}
