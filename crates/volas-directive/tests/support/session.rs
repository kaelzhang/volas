//! Advance a cached column's live session by one row through the cache publication
//! interface: lend the continuation, step it, then publish or hand it back.
use volas_core::dataframe::CachePublication;
use volas_core::{DataFrame, Result};
use volas_directive::types::Ast;

pub fn advance_cached_session(
    df: &mut DataFrame, input: Option<&DataFrame>, name: &str, node: &Ast, position: (usize, usize),
) -> Result<Option<f64>> {
    let Some(mut session) = df.open_computed_session(name) else { return Ok(None) };
    let stepped = volas_directive::exec::advance_cached_session(input.unwrap_or(df), node, position, &mut session);
    match stepped {
        Ok(Some(value)) => df.publish_computed(name, CachePublication::Next { value, session }).map(|()| Some(value)),
        other => {
            df.abort_computed_session(name, session);
            other
        }
    }
}
