//! Cases that supply explicit assignment or checkpoint publication inputs.

#[path = "cache_binding_publication.rs"]
mod cache_binding_publication;
#[path = "directive_invariants.rs"]
mod directive_invariants;
#[path = "live_checkpoint_cost.rs"]
mod live_checkpoint_cost;
#[path = "live_compact_tail_atomic.rs"]
mod live_compact_tail_atomic;
#[path = "live_lead_multicolumn_admission.rs"]
mod live_lead_multicolumn_admission;
#[path = "live_na_model_frame.rs"]
mod live_na_model_frame;
#[path = "live_state_materialization.rs"]
mod live_state_materialization;
#[path = "publish_rebind.rs"]
mod publish_rebind;
#[path = "runtime_continuation_and_bounds.rs"]
mod runtime_continuation_and_bounds;
#[path = "snapshot_continuation.rs"]
mod snapshot_continuation;
#[path = "history_checkpoints/mod.rs"]
mod history_checkpoints;
