//! Arrow C-Data / C-Stream bridge for [`volas`](https://crates.io/crates/volas).
//!
//! Not re-exported by the `volas` facade (so `volas` stays free of `arrow-rs` dependencies);
//! depend on `volas-arrow` directly if you need the Arrow bridge. Its API carries no stability
//! promise across minor releases.
//!
//! A zero-copy bridge between volas `Column`s and Arrow arrays.
//!
//! arrow-rs lives **only** in this crate — `volas-core` stays dependency-light and
//! the Python layer composes this bridge with the C-Data interface.
//!
//! ## Ownership contract
//! Arrow data is immutable. Imports borrow matching numeric and nanosecond datetime
//! buffers by default and rebuild validity as needed. An import with
//! [`ImportOptions::copy`] set takes an owned snapshot. Every C Data or C Stream
//! producer must supply live, readable structs and buffers and valid callbacks.
//! The producer and every alias must also keep borrowed buffers immutable while
//! any imported column or view survives.
//! Conversion layouts still copy. Exports share read-only data buffers; bool and
//! validity are repacked.
//!
//! ## Alignment
//! Arrow defines what is admissible: a buffer aligned to the width of its items, at
//! most 8 bytes. A buffer below that is malformed. Rust borrows a typed slice only on
//! its type's own alignment — 16 bytes for a string view or a decimal — so such an
//! Arrow-valid buffer is read through checked byte views until the import, once
//! admitted, copies its live slice into aligned memory. C-Data, capsule and stream
//! imports take that decision alike.
//!
//! ## Memory budget
//! All allocations flow through [`volas_core::budget::MemoryBudget`] reservations.
//! Standalone imports use host physical memory as their limit, which
//! [`ImportOptions::max_bytes`] can lower. Imports with [`BudgetImportOptions`] use
//! the caller's memory budget.

use std::panic::RefUnwindSafe;
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};

#[cfg(test)]
mod lib_tests;

use arrow_buffer::alloc::Allocation;
use arrow_buffer::Buffer as ArrowBuffer;

/// Default ownership policy for all Arrow-family imports, including Python bindings.
pub const DEFAULT_IMPORT_COPY: bool = false;

mod align;
mod c_abi;
mod chunks;
mod export;
mod ffi;
mod import;
mod request;
mod rows;
mod schema;
mod stream;

#[cfg(test)]
pub(crate) use export::column_to_arrow;
pub use ffi::{column_to_c_data, column_to_c_data_in, column_to_c_schema, ArrowInput};
pub use import::{ArrowColumnImport, BudgetImportOptions, ImportOptions};
#[cfg(test)]
pub(crate) use import::{column_from_arrow, column_from_arrow_with};
pub use request::{check_column_request, check_frame_request};
pub use schema::ColumnSchema;
pub use stream::{
    frame_to_c_stream_in_budget, import_column_stream, import_column_stream_in,
    import_frame_stream, import_frame_stream_bytes, import_frame_stream_in, take_c_stream,
};
// Re-exported so the Python layer wraps these in PyCapsules without depending on
// arrow-rs directly — the bridge keeps arrow-rs entirely within this crate.
pub use arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
pub use arrow_array::ffi_stream::FFI_ArrowArrayStream;
pub use arrow_schema::Schema as ArrowSchema;

/// Zero-allocation shared no-op `Allocation` handle used when an external AR7
/// `KeepAlive` (attached to `FFI_ArrowArray` or `ReadableArray`) owns the backing
/// storage lifetime without per-buffer `Arc::new`.
struct NoopAllocation;
impl RefUnwindSafe for NoopAllocation {}

pub(crate) fn noop_arrow_allocation() -> Arc<dyn Allocation> {
    static NOOP: OnceLock<Arc<dyn Allocation>> = OnceLock::new();
    Arc::clone(NOOP.get_or_init(|| Arc::new(NoopAllocation)))
}

/// Wrap `[ptr, ptr + bytes)` as an Arrow buffer whose lifetime is owned by an
/// external fallible AR7 [`volas_core::budget::KeepAlive`].
///
/// # Safety
/// The caller must guarantee that the backing `KeepAlive` outlives the returned
/// [`ArrowBuffer`] and every clone derived from it, and that `[ptr, ptr + bytes)`
/// remains initialized and immutable for that entire lifetime.
pub(crate) unsafe fn arrow_buffer_view(ptr: NonNull<u8>, bytes: usize) -> ArrowBuffer {
    unsafe { ArrowBuffer::from_custom_allocation(ptr, bytes, noop_arrow_allocation()) }
}

/// Single mapping point from arrow-rs errors to `volas_core::VolasError`.
pub(crate) fn arrow_error(error: arrow_schema::ArrowError) -> volas_core::VolasError {
    match error {
        arrow_schema::ArrowError::MemoryError(message) => {
            volas_core::VolasError::quantized_memory_failure(
                message,
                volas_core::MemoryRefusalOrigin::Allocator,
                0,
                0,
                0,
                0,
            )
        }
        other => volas_core::VolasError::Value(format!("Arrow C-Data interface error: {other}")),
    }
}
