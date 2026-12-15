//! Internal sub-crate of [`volas`](https://crates.io/crates/volas); its API carries no stability promise — depend on `volas` instead.
//!
//! Parses `"ma:5@close"`-style directive strings into an AST and executes them
//! against a `volas_core::DataFrame`.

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

pub use bind::{bind_command, bind_dataframe, bind_form, bind_frame, bind_frame_resolved, check_bare, uses_command_shadow};
pub use exec::execute;
pub use frame_runtime::PreparedCache;
#[doc(hidden)]
pub use frame_runtime::{advance_cached_in_budget, execute_at_in};
pub use live::{bind_live_frame, namespace, ComputedMeta, LiveFrame};
#[doc(hidden)]
pub use live::{BoundedLookback, BoundedOptions, WindowState};
pub use parser::{canonical_data_name, parse, parse_cst};
#[doc(hidden)]
pub use exec_resume::resume_cache_in;
#[doc(hidden)]
pub use exec_resume::history::raw_checkpoint_extent_is_valid;
#[doc(hidden)]
pub use exec_resume::window_history::CheckpointStageLayout;
pub use spec::is_bare_command;
pub use stringify::{stringify, Render};
pub use types::{Ast, Continuation, Op};

#[cfg(test)]
extern crate self as volas_directive;
#[cfg(test)]
#[path = "../tests/support/checkpoints.rs"]
pub(crate) mod checkpoint_fixtures;

#[cfg(test)]
#[path = "../tests/support/session.rs"]
mod session_fixtures;

#[cfg(test)]
#[path = "../../volas-core/tests/support/allocation.rs"]
mod test_allocation;

#[cfg(test)]
#[path = "../tests/support/replay_staging.rs"]
mod replay_staging_tests;

#[cfg(test)]
#[path = "../tests/support/pending_records.rs"]
mod pending_record_tests;

#[cfg(test)]
#[path = "../tests/owner_cases/mod.rs"]
mod owner_cases;

#[cfg(test)]
#[path = "../tests/matrix/mod.rs"]
mod fixture_matrix;

#[cfg(test)]
#[path = "../tests/support/memory_subprocess.rs"]
mod memory_subprocess;

#[cfg(test)]
#[path = "../tests/support/replay_oracles.rs"]
mod replay_oracles;

#[cfg(test)]
#[path = "../tests/support/snapshot_fixtures.rs"]
mod snapshot_fixtures;

#[cfg(test)]
#[path = "../tests/support/truncated_rows.rs"]
mod truncated_rows;
