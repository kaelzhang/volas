//! Thread-local allocation accounting: input construction stays outside the measured call.

#[global_allocator]
static ALLOCATOR: volas_core::test_support::CountingAllocator =
    volas_core::test_support::CountingAllocator;

#[allow(unused_imports)]
pub use volas_core::test_support::measure;
