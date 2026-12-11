//! volas-directive: parse `"ma:5@close"`-style strings into an AST and execute
//! them against a `volas_core::DataFrame`.

mod bind;
mod operands;
mod replay;
pub mod exec;
mod frame_runtime;
mod exec_resume;
mod element;
pub mod live;
pub mod lookback;
pub mod parser;
pub mod spec;
pub mod stringify;
pub mod types;

pub use bind::{bind_command, bind_form, bind_frame, bind_frame_resolved, canonical_data_name, check_bare, is_bare_command, uses_command_shadow};
pub use exec::execute;
pub use exec_resume::inputs_present;
pub use frame_runtime::{CacheWindow, PreparedCache};
#[doc(hidden)]
pub use frame_runtime::advance_cached;
pub use live::{namespace, ComputedMeta, LiveFrame, WindowState};
pub use parser::{parse, parse_cst};
pub use replay::{checkpoint_at, refresh_frame, stage_checkpoint_at, states_at};
pub use stringify::stringify;
pub use types::{Ast, ChainPlan, Continuation, Op};

#[cfg(test)]
extern crate self as volas_directive;
#[cfg(test)]
#[path = "../tests/support/checkpoints.rs"]
mod checkpoint_fixtures;
