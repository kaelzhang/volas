//! Test-only convenience wrappers around budgeted directive runtime entries.
use volas_core::{MemoryBudget, Result};
use volas_directive::{
    live::{CarriedStates, Checkpoint, LiveFrame},
    types::Ast,
};

#[allow(dead_code)]
pub fn advance_cached_session(
    df: &mut LiveFrame, input: Option<&LiveFrame>, name: &str, node: &Ast, position: (usize, usize),
) -> Result<Option<f64>> {
    volas_directive::advance_cached_in_budget(df, name, node, position, input, &mut MemoryBudget::host_default()).map(|value| value.map(|value| {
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

#[allow(dead_code)]
pub fn checkpoint_at(frame: &LiveFrame, name: &str, at: usize) -> Result<Option<Checkpoint>> {
    volas_directive::checkpoint_at_in(frame, name, at, &mut MemoryBudget::host_default())
}

#[allow(dead_code)]
pub fn states_at(frame: &LiveFrame, name: &str, end: usize) -> Result<Option<CarriedStates>> {
    volas_directive::states_at_in(frame, name, end, &mut MemoryBudget::host_default())
}

#[allow(dead_code)]
pub fn stage_checkpoint_at(
    frame: &LiveFrame,
    name: &str,
    at: usize,
) -> Result<Option<(Checkpoint, Vec<Checkpoint>)>> {
    volas_directive::stage_checkpoint_at_in_budget(frame, name, at, &mut MemoryBudget::host_default())
}
