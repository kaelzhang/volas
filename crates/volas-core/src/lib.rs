//! Internal sub-crate of [`volas`](https://crates.io/crates/volas); its API carries no stability promise — depend on `volas` instead.
//!
//! The pure-Rust data model behind `volas`: columnar storage, indexing,
//! datetime/timezone handling, memory admission, and column/frame reductions
//! (no pyo3, no technical-indicator engine, no directive engine) so it builds
//! and unit-tests with plain `cargo test`.

#[doc(hidden)]
pub mod bounds;
mod buffer;
#[cfg(test)]
extern crate self as volas_core;

pub mod materialization;
pub use materialization::{
    admit_bytes, admit_hashset, frame_shell_bytes, grow_hashset, grow_hashset_in_budget,
    grow_hashset_with_base, grow_vec_with_base, hashmap_table_bytes, hashset_table_bytes,
    hashtable_bytes, repeat_rows, reserve_row_storage, reserve_rows,
    AdmittedPlan, BudgetScope, BufferKind, Lifetime, MaterializationPlan, MemoryBudget, MemoryReservation, PlanSlot, ReservationStage,
    ShareKey, SharingMode, ValiditySpec, BUFFER_OWNER_BYTES, VALIDITY_OWNER_BYTES,
};
pub mod column;
pub mod dataframe;
pub mod datetime;
mod dtype;
mod error;
mod seeded_hash;
pub use seeded_hash::{SeededHashBuilder, SeededHashMap, SeededHashSet};
mod host;
pub use host::host_memory;
pub mod index;
pub mod missing;
pub mod numeric;
mod series;
mod stats;
mod strbuf;
pub mod tz;
mod validity;

pub use buffer::{Buffer, Element, Float, NanFact};
pub use strbuf::{StrBuffer, StrBufferBuilder};
#[doc(hidden)]
pub use column::explicit_infinity;
pub use column::{
    admit_column_bytes, plan_astype_unbuilt, text_cast_price,
    CastTarget, CellReplacement, ClipBound, DatetimeField, DatetimeName, DatetimeParseErrors,
    DatetimePredicate, distinct_column_bytes, na_storage_bytes, plan_column_op, sum_column_bytes,
    TextCastCell, TextCastPrice,
    AdmittedColumnOps, ArithOp, BinOp, BoolOp, CmpOp, Column,
    ColumnExport, ColumnIdentity, ColumnOp, ColumnOpAction, ColumnOpPlan,
    ColumnView, CombineOp, FoldPlan, LosslessCast, Operand, OperandShape, RowGroups, Scalar,
    UnaryOp,
};
pub use column::{arith_f64, bitwise_dtype_error, compare_numeric, kleene, neg_numeric, plan_cast_unbuilt, CellKey, Placement, SortOptions};
pub use column::reduce::{
    reduce_bool_scalars, reduce_scalars, validate_quantile, BoolReduction, NumericFold,
    QuantileInterpolation, Reduction, ReductionOptions,
};
pub use column::selection::Replacement;
pub use missing::{FloatFacts, FloatNaNMode, NanPolicy};
pub use stats::RankMethod;
pub use numeric::{binary_supertype, f16_bits_to_f64, fits, Numeric};
pub use validity::{Bitmap, BitmapView, Validity, ValidityBuilder};
#[doc(hidden)]
pub use datetime::{TextInstant, TextInstantCmp};
pub use dataframe::{CellWrite, CellWrites, DataFrame, DuplicateKeep, FrameSlicePlan, SliceMode};
#[doc(hidden)]
pub use dataframe::CompactReplacements;
pub use dtype::DType;
pub use error::{ErrorKind, IoFailure, Result, ValueConflict, VolasError};
pub use index::{
    admit_rows, Index, IndexKind, IntBound, Label, NumericSlice, PeriodGranularity, PeriodRows,
    RangeLabels, SliceBound, MAX_ROWS,
};
pub use series::Series;
pub use tz::{Tz, ZoneRules};
