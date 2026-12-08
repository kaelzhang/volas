//! volas-core: the pure-Rust data model behind the `volas` Python package.
//!
//! Storage primitives only (no pyo3, no numeric kernels, no directive engine) so
//! it builds and unit-tests with plain `cargo test` and is reusable as a library.

pub mod buffer;
pub mod materialization;
pub use materialization::{
    admit_bytes, admit_hashmap, admit_hashset, admit_storage, grow_hashmap,
    grow_hashmap_in_budget, grow_hashmap_with_base, grow_hashset, grow_hashset_in_budget,
    grow_hashset_with_base, grow_vec_with_base, hashmap_table_bytes, hashset_table_bytes,
    repeat_rows, reserve_row_storage, reserve_rows, AdmittedPlan, BudgetScope, BufferKind,
    Lifetime, MaterializationPlan, MemoryBudget, PlanSlot, ShareKey,
    SharingMode, ValiditySpec,
};
pub mod column;
pub mod dataframe;
pub mod datetime;
pub mod dtype;
pub mod error;
pub mod fxhash;
pub mod seeded_hash;
pub use seeded_hash::{SeededHashBuilder, SeededHashMap, SeededHashSet};
mod host;
pub use host::host_memory;
pub mod index;
pub mod missing;
pub mod numeric;
pub mod series;
pub mod stats;
pub mod strbuf;
pub mod tz;
pub mod validity;

pub use buffer::{Buffer, Element, Float, NanFact};
pub use strbuf::{StrBuffer, StrBufferBuilder};
pub use column::{
    admit_column_bytes, astype_str_cell_max, astype_str_payload_bytes, plan_astype_unbuilt, text_cast_price,
    CastTarget, CellReplacement, ClipBound, na_storage_bytes, plan_column_op, plan_ingest_datetime, sum_column_bytes,
    TextCastCell, TextCastPrice,
    AdmittedColumnOps, ArithOp, BinOp, BoolOp, CmpOp, Column,
    ColumnBorrowExport, ColumnExport, ColumnIdentity, ColumnOp, ColumnOpAction, ColumnOpPlan,
    ColumnView, CombineOp, FoldPlan, LosslessCast, Operand, OperandShape, RowGroups, Scalar,
    UnaryOp, WindowOutputKind,
};
pub use numeric::{binary_supertype, fits, Numeric};
pub use validity::{Bitmap, Validity, ValidityBuilder};
pub use dataframe::{
    AdmittedAppend, AdmittedBar, AdmittedBars, BarReduction, Carried, CarriedStates, CheckpointFold, CompactionCheckpoint, Derivation, FoldLayout, FrameSlicePlan, Anchors, CellWrite, CellWrites, Checkpoint, CheckpointRef, ComputedContinuation, Continuation, DataFrame, Directive, History, Reach, Replay, Retained, StaleComputed, StateWords,
};
pub use dtype::DType;
pub use error::{IoFailure, Result, VolasError};
pub use index::{admit_rows, Index, IndexKind, IntBound, Label, NumericSlice, SliceBound, MAX_ROWS};
pub use series::Series;
pub use tz::Tz;
