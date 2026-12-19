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
pub use exec::{execute, execute_in};
pub use live::{
    bind_live_frame, namespace, AbsRange, AbsRow, BoundRejection, BoundedError, BoundedLookback,
    BoundedOptions, ContinuationBytes, ContinuationError, ContinuationIndexKind, DirectiveError,
    FrameEdit, LiveConflict, LiveFrame, RefreshOutcome, RowSelection, ServiceError,
    VisRow, VisibleView,
};
pub use parser::{canonical_data_name, parse, parse_cst};
pub use spec::is_bare_command;
pub use stringify::{stringify, Render};
pub use types::{Ast, Continuation, Op};

#[cfg(test)]
extern crate self as volas_directive;

#[cfg(test)]
#[global_allocator]
static ALLOCATOR: volas_core::test_support::CountingAllocator =
    volas_core::test_support::CountingAllocator;

#[cfg(test)]
#[path = "../tests/support/memory_subprocess.rs"]
mod memory_subprocess;
