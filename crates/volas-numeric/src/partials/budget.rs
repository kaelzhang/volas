//! Byte allowance for live heap-backed expansion words.

use std::sync::Mutex;

/// The allowance shared by expansions within one request.
#[derive(Debug)]
pub struct SpillBudget {
    remaining: Mutex<u128>,
}

/// The request or allocator could not supply expansion storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpillExhausted;

impl SpillBudget {
    pub fn new(bytes: u128) -> Self {
        Self { remaining: Mutex::new(bytes) }
    }

    pub(super) fn charge(&self, bytes: u128) -> Result<(), SpillExhausted> {
        let mut remaining = self.remaining.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        *remaining = remaining.checked_sub(bytes).ok_or(SpillExhausted)?;
        Ok(())
    }

    pub(super) fn release(&self, bytes: u128) {
        let mut remaining = self.remaining.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        *remaining += bytes;
    }
}

#[inline]
pub(crate) fn ordinary<T>(result: Result<T, SpillExhausted>) -> T {
    result.expect("cannot allocate numeric expansion storage")
}

/// The request prices the box separately from the words stored in it.
pub(crate) fn try_box<T>(value: T) -> Result<Box<T>, SpillExhausted> {
    let mut storage = Vec::new();
    storage.try_reserve_exact(1).map_err(|_| SpillExhausted)?;
    storage.push(value);
    let boxed: Box<[T; 1]> = storage.into_boxed_slice().try_into().map_err(|_| SpillExhausted)?;
    // SAFETY: a one-element array has the same layout as its element.
    Ok(unsafe { Box::from_raw(Box::into_raw(boxed).cast::<T>()) })
}
