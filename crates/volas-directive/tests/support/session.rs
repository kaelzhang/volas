//! Advance a cached column by one row through the core's one-row entry, as the
//! frame runtime does.
use volas_core::Result;
use volas_directive::{live::LiveFrame, types::Ast};

pub fn advance_cached_session(
    df: &mut LiveFrame, input: Option<&LiveFrame>, name: &str, node: &Ast, position: (usize, usize),
) -> Result<Option<f64>> {
    volas_directive::advance_cached_in_budget(df, name, node, position, input, &mut volas_core::MemoryBudget::host_default()).map(|value| value.map(|value| {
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
