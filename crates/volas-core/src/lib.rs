//! volas-core: the pure-Rust data model behind the `volas` Python package.
//!
//! Storage primitives only (no pyo3, no numeric kernels, no directive engine) so
//! it builds and unit-tests with plain `cargo test` and is reusable as a library.

pub mod buffer;
mod capacity;
pub use capacity::{
    admit_bytes, admit_hashset, admit_storage, hashset_table_bytes, repeat_rows,
    reserve_row_storage, reserve_rows,
};
pub mod column;
pub mod dataframe;
pub mod datetime;
pub mod decimal;
pub mod dtype;
pub mod error;
#[doc(hidden)]
pub mod float;
pub mod fxhash;
pub mod seeded_hash;
pub use seeded_hash::{SeededHashBuilder, SeededHashMap, SeededHashSet};
mod host;
pub use host::host_memory;
pub mod index;
pub mod isa;
pub mod missing;
pub mod numeric;
pub mod series;
pub mod stats;
pub mod strbuf;
pub mod tz;
pub mod validity;

pub use buffer::{Buffer, Element, Float, NanFact};
pub use strbuf::{StrBuffer, StrBufferBuilder};
pub use column::{admit_column_bytes, dtype_storage_bytes, na_storage_bytes, sum_column_bytes, BinOp, BoolOp, CmpOp, Column, ColumnBorrowExport, ColumnExport, ColumnIdentity, ColumnView, CombineOp, RowGroups, Scalar};
pub use numeric::{binary_supertype, fits, Numeric};
pub use validity::{Bitmap, Validity};
pub use dataframe::{
    AdmittedAppend, AdmittedBar, AdmittedBars, Carried, CarriedStates, CheckpointFold, CompactionCheckpoint, Derivation, FoldLayout, Anchors, CellWrite, CellWrites, Checkpoint, CheckpointRef, ComputedContinuation, Continuation, DataFrame, Directive, History, Reach, Replay, Retained, StaleComputed, StateWords,
};
pub use dtype::DType;
pub use error::{IoFailure, Result, VolasError};
pub use index::{admit_rows, Index, IndexKind, IntBound, Label, NumericSlice, SliceBound, MAX_ROWS};
pub use series::Series;
pub use tz::Tz;
