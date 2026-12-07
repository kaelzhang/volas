//! Advance a cached column by one row through the core's one-row entry, as the
//! frame runtime does.
use volas_core::{DataFrame, Result};
use volas_directive::types::Ast;

pub fn advance_cached_session(
    df: &mut DataFrame, input: Option<&DataFrame>, name: &str, node: &Ast, position: (usize, usize),
) -> Result<Option<f64>> {
    volas_directive::frame_runtime::advance_cached(df, name, node, position, input)
}
