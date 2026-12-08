//! Capture carried state at a known prefix boundary.

use crate::operands::Frame;
use crate::types::Ast;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Use {
    Preserve,
    Values,
}

pub(crate) fn seal(df: Frame<'_>, node: &Ast, end: usize) -> volas_core::Result<Option<Vec<f64>>> {
    super::initial_state::initial_state_in(df, node, end)
}

/// A replay hands its complete current snapshot to the live cache.
pub(super) fn live(df: Frame<'_>, node: &Ast, words: &[f64]) -> volas_core::Result<Option<Vec<f64>>> {
    if super::chain::chained(node) { return super::chain::live(df, node, words); }
    let mut live = df.alloc(words.len(), "live continuation words", size_of_val(words) as u128)?;
    live.extend_from_slice(words);
    Ok(Some(live))
}
