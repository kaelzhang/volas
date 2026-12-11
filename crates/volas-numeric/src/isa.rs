//! Instruction-set selection for the kernels that use fused multiply-add.
//!
//! The exact-arithmetic helpers (the error-free products and remainders of the exact
//! window sums, correctly rounded decimal rounding) call `f64::mul_add`. Its result is
//! defined by IEEE 754 — `a·b + c` rounded once — so it is the same number whether the
//! CPU computes it with an FMA instruction or the platform's `fma` function computes it
//! in software. Only the speed differs.
//!
//! aarch64 has FMA in its baseline instruction set. x86-64 does not: the published
//! wheels target the baseline x86-64 CPU, which runs on machines and virtual machines
//! without FMA. So on x86 a kernel declared through [`crate::fma_dispatch!`] is compiled twice
//! — once for the baseline CPU, where `mul_add` calls the platform's `fma`, and once with
//! the `fma` target feature, where it is one instruction — and each call takes the FMA
//! build when `isa::fma` reports that this CPU supports it. Both builds compute the same
//! bits; `baseline` runs code on the baseline build so tests can compare the two.

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(test, volas_test_work)
))]
use std::sync::atomic::{AtomicUsize, Ordering};

/// How many [`baseline`] calls are running, in any thread.
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(test, volas_test_work)
))]
static BASELINE: AtomicUsize = AtomicUsize::new(0);

/// Whether a kernel declared through [`crate::fma_dispatch!`] takes its FMA build on this call:
/// the CPU and the operating system support FMA, and no `baseline` call is running.
#[inline]
pub fn fma() -> bool {
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(test, volas_test_work)
    ))]
    {
        std::arch::is_x86_feature_detected!("fma") && BASELINE.load(Ordering::Relaxed) == 0
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(any(test, volas_test_work))
    ))]
    {
        std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        cfg!(any(target_arch = "aarch64", target_feature = "fma"))
    }
}

/// Run `f` with every kernel declared through [`fma_dispatch!`] taking its baseline
/// build — how tests compare the two builds of each kernel. The selection is
/// process-wide: while `f` runs, a kernel called from any thread takes the baseline
/// build, which computes the same bits more slowly. On a target whose baseline
/// instruction set has FMA there is one build, and `f` simply runs.
#[cfg(any(test, volas_test_work))]
pub fn baseline<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        /// Ends this call's selection, also when `f` panics.
        struct Release;
        impl Drop for Release {
            fn drop(&mut self) {
                BASELINE.fetch_sub(1, Ordering::Relaxed);
            }
        }
        BASELINE.fetch_add(1, Ordering::Relaxed);
        let _release = Release;
        f()
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        f()
    }
}

/// Declare a function whose body uses `f64::mul_add` so that, on x86, it is compiled
/// for the baseline CPU and for FMA and dispatched by `isa::fma` on every call. On
/// every other target it expands to the function exactly as written.
///
/// The function is written as usual, with two restrictions that let the macro forward
/// its arguments: generic parameters go in square brackets, and parameters are plain
/// `name: Type` (no `mut` patterns — rebind inside the body). Generic arguments the
/// parameters do not determine (a const generic) are passed as `fn name[..]::[..](..)`.
/// The body's closures are compiled with it; a function it calls gets the FMA build only
/// where it inlines into the body (the helpers that call `mul_add` are
/// `#[inline(always)]`), so a kernel's own loop helpers that do not inline are declared
/// through this macro too.
///
/// ```
/// volas_numeric::fma_dispatch! {
///     /// `x·y + z`, rounded once.
///     pub fn fused_sum[T: Copy + Into<f64>](x: T, y: f64, z: f64) -> f64 {
///         x.into().mul_add(y, z)
///     }
/// }
/// assert_eq!(fused_sum(0.1f64, 10.0, -1.0), 0.1f64.mul_add(10.0, -1.0));
/// # #[cfg(volas_test_work)]
/// # assert_eq!(volas_numeric::isa::baseline(|| fused_sum(0.1f64, 10.0, -1.0)), fused_sum(0.1f64, 10.0, -1.0));
/// ```
#[macro_export]
macro_rules! fma_dispatch {
    (
        $(#[$attr:meta])*
        $vis:vis fn $name:ident ($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block
    ) => {
        $crate::fma_dispatch! { @emit [$(#[$attr])*] [$vis] $name [] [] ($($arg: $ty),*) [$($ret)?] $body }
    };
    (
        $(#[$attr:meta])*
        $vis:vis fn $name:ident [$($gen:tt)*] ($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block
    ) => {
        $crate::fma_dispatch! { @emit [$(#[$attr])*] [$vis] $name [$($gen)*] [] ($($arg: $ty),*) [$($ret)?] $body }
    };
    (
        $(#[$attr:meta])*
        $vis:vis fn $name:ident [$($gen:tt)*] :: [$($given:tt)*] ($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block
    ) => {
        $crate::fma_dispatch! { @emit [$(#[$attr])*] [$vis] $name [$($gen)*] [$($given)*] ($($arg: $ty),*) [$($ret)?] $body }
    };
    (@emit [$($attr:tt)*] [$vis:vis] $name:ident [$($gen:tt)*] [$($given:tt)*] ($($arg:ident: $ty:ty),*) [$($ret:ty)?] $body:block) => {
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        $($attr)*
        $vis fn $name<$($gen)*>($($arg: $ty),*) $(-> $ret)? $body

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        $($attr)*
        $vis fn $name<$($gen)*>($($arg: $ty),*) $(-> $ret)? {
            #[inline(always)]
            fn baseline<$($gen)*>($($arg: $ty),*) $(-> $ret)? $body
            // Its own copy of the body, not a call of `baseline`: the closures in it are
            // then its own, compiled for FMA, as are the iterator adapters that only it
            // calls (they inline into their one caller).
            #[target_feature(enable = "fma")]
            fn fused<$($gen)*>($($arg: $ty),*) $(-> $ret)? $body
            if $crate::isa::fma() {
                // SAFETY: `isa::fma` holds only where the CPU and the OS support FMA.
                unsafe { fused::<$($given)*>($($arg),*) }
            } else {
                baseline::<$($given)*>($($arg),*)
            }
        }
    };
}
