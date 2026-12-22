//! Thread-local allocation accounting: input construction stays outside the measured call.

#[global_allocator]
static ALLOCATOR: volas_core::test_support::CountingAllocator =
    volas_core::test_support::CountingAllocator;

#[allow(dead_code, unused_imports)]
pub use volas_core::test_support::measure;

/// Measure net live heap bytes (`alloc - dealloc`, clamped at 0) allocated on
/// the current thread during `f` and still live when `f` returns.
#[allow(dead_code)]
pub fn measure_net_live<T>(f: impl FnOnce() -> T) -> (T, u128) {
    let (out, net) = volas_core::test_support::measure_retained(f);
    (out, net.max(0) as u128)
}
