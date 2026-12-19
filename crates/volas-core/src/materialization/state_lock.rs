//! A small lock for state owners whose cold path has an allocation bound.
//!
//! # Platform rationale (V-15)
//!
//! On Apple targets (`target_vendor = "apple"`), `std::sync::Mutex` on older
//! macOS / libSystem toolchains lazily heap-allocates a 64-byte boxed
//! `pthread_mutex_t` on first lock, which violates `volas-core`'s zero-surprise
//! allocation bound on cold ledger/admission paths and breaks strict allocator
//! accounting tests. Wrapping `libc::os_unfair_lock` inline avoids any hidden
//! heap allocation, provides kernel-mediated priority-inheriting sleep under
//! contention, and keeps `StateLock<T>` small and inline. On non-Apple targets
//! `std::sync::Mutex` is already an inline futex-backed lock (no heap box), so
//! `StateLock<T>` delegates directly to it.

use std::ops::DerefMut;

#[cfg(target_vendor = "apple")]
mod platform {
    use std::cell::UnsafeCell;
    use std::marker::PhantomData;
    use std::ops::{Deref, DerefMut};

    pub struct StateLock<T> {
        lock: UnsafeCell<libc::os_unfair_lock>,
        value: UnsafeCell<T>,
    }

    // SAFETY: Shared access to the value requires holding the native lock.
    unsafe impl<T: Send> Sync for StateLock<T> {}

    impl<T> StateLock<T> {
        pub const fn new(value: T) -> Self {
            Self { lock: UnsafeCell::new(libc::OS_UNFAIR_LOCK_INIT), value: UnsafeCell::new(value) }
        }

        pub fn lock(&self) -> impl DerefMut<Target = T> + '_ {
            // SAFETY: The lock is initialized and the borrow pins its address
            // for as long as the non-Send guard can hold it.
            unsafe { libc::os_unfair_lock_lock(self.lock.get()) };
            Guard { owner: self, _thread: PhantomData }
        }

        pub fn get_mut(&mut self) -> &mut T {
            self.value.get_mut()
        }
    }

    struct Guard<'a, T> {
        owner: &'a StateLock<T>,
        _thread: PhantomData<*mut ()>,
    }

    impl<T> Deref for Guard<'_, T> {
        type Target = T;

        fn deref(&self) -> &T {
            // SAFETY: The guard holds the lock.
            unsafe { &*self.owner.value.get() }
        }
    }

    impl<T> DerefMut for Guard<'_, T> {
        fn deref_mut(&mut self) -> &mut T {
            // SAFETY: The guard has exclusive access while holding the lock.
            unsafe { &mut *self.owner.value.get() }
        }
    }

    impl<T> Drop for Guard<'_, T> {
        fn drop(&mut self) {
            // SAFETY: This thread locked the owner and has not unlocked it.
            unsafe { libc::os_unfair_lock_unlock(self.owner.lock.get()) };
        }
    }
}

#[cfg(not(target_vendor = "apple"))]
mod platform {
    use std::ops::DerefMut;
    use std::sync::{Mutex, PoisonError};

    pub struct StateLock<T>(Mutex<T>);

    impl<T> StateLock<T> {
        pub const fn new(value: T) -> Self {
            Self(Mutex::new(value))
        }

        pub fn lock(&self) -> impl DerefMut<Target = T> + '_ {
            self.0.lock().unwrap_or_else(PoisonError::into_inner)
        }

        pub fn get_mut(&mut self) -> &mut T {
            self.0.get_mut().unwrap_or_else(PoisonError::into_inner)
        }
    }
}

pub use platform::StateLock;

impl<T: Default> Default for StateLock<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for StateLock<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.lock().deref_mut().fmt(f)
    }
}
