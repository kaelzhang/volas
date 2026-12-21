//! Internal sub-crate of [`volas`](https://crates.io/crates/volas); its API carries no stability promise — depend on `volas` instead.
//!
//! The pure-Rust data model behind `volas`: columnar storage, indexing,
//! datetime/timezone handling, memory admission, and column/frame reductions
//! (no pyo3, no technical-indicator engine, no directive engine) so it builds
//! and unit-tests with plain `cargo test`.

#[doc(hidden)]
pub mod bounds;
pub use bounds::{admit_rows, MAX_ROWS};
mod buffer;
mod coords;
pub use coords::{ColPos, InstantNs, PhysicalRow};
#[cfg(test)]
extern crate self as volas_core;

pub mod budget;
pub mod materialization;
#[cfg(feature = "test-support")]
pub use materialization::test_support;
pub use materialization::{
    AdmittedArc, AdmittedDeque, AdmittedHashMap, AdmittedHashSet, AdmittedString, AdmittedVec,
    AllocSink, AllocationOwner, BudgetLedgerHandle, BudgetScope, MemoryBudget, MemoryReport,
    MemoryReservation, ServingLeases,
};
pub mod column;
pub mod dataframe;
pub mod datetime;
mod dtype;
mod error;
mod ops;
pub use ops::{ArithOp, BinOp, BoolOp, ClipBound, CmpOp, RankMethod, UnaryOp};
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
pub use column::fold::same_fold_value;
pub use column::{
    arith_f64, bitwise_dtype_error, compare_numeric, kleene, neg_numeric, CastTarget, CellKey,
    CellReplacement, Column, ColumnExport, ColumnIdentity, ColumnView, CombineOp, DatetimeField,
    DatetimeName, DatetimeParseErrors, DatetimePredicate, FoldPlan, MembershipInput,
    MembershipValue, Operand, Placement, RowGroups, Scalar, SortOptions,
};
pub use column::reduce::{
    reduce_bool_scalars, reduce_scalars, reduction_special, BoolReduction, NumericFold,
    Reduction, ReductionOptions,
};
pub use volas_numeric::QuantileMethod;
pub use column::selection::Replacement;
pub use missing::{FloatFacts, FloatNaNMode, NanPolicy};
pub use numeric::{binary_supertype, fits, Numeric};
pub use validity::{AdmittedValidityBuilder, Bitmap, BitmapView, Validity, ValidityBuilder};
pub use dataframe::{CellWrite, DataFrame, DuplicateKeep, SliceMode, StagedCellWrites};
pub use dtype::DType;
pub use error::{MemoryFailure, MemoryRefusalOrigin, Result, VolasError};
pub use index::{
    Index, IndexKind, IntBound, Label, NumericSlice, PeriodGranularity, PeriodRows, RangeLabels,
    SliceBound,
};
pub use series::Series;
pub use tz::{read_zone_file, Tz, ZoneReadError, ZoneRules};
