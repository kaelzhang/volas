//! Exact sums over a retained FIFO, with resumable numeric state.

mod codec;
mod indexed;
mod sparse;
#[cfg(test)]
mod tests;

pub use indexed::SlidingWideSums;

use std::mem::size_of;

use crate::wide::{Wide, WideSum};

use super::{charge, shifted::NonFinite};
use sparse::{EXPONENT_MARGIN, SparseSum};

const COMPACT_TERMS: usize = 64;
const WORK_TERMS: usize = COMPACT_TERMS + 1;
const MAX_COUNT: u64 = 1 << 53;
const COMPACT_BYTES: usize = WORK_TERMS * size_of::<Wide>();

/// A numeric state could not be admitted or its storage could not be reserved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WideWindowError {
    Invalid,
    Memory,
}

#[derive(Clone, Copy, Default)]
struct Counts {
    special: NonFinite,
    negative_zero: usize,
}

impl Counts {
    fn add(&mut self, value: Wide) {
        if !value.is_finite() {
            self.special.add(value.parts().0);
        } else {
            self.negative_zero += usize::from(is_negative_zero(value));
        }
    }

    fn remove(&mut self, value: Wide) {
        if !value.is_finite() {
            self.special.sub(value.parts().0);
        } else {
            self.negative_zero -= usize::from(is_negative_zero(value));
        }
    }
}

fn is_negative_zero(value: Wide) -> bool {
    value.parts().0.to_bits() == (-0.0_f64).to_bits()
}

fn finite_term(value: Wide) -> bool {
    value.is_finite() && !value.is_zero()
}

fn fits_compact(value: Wide) -> bool {
    !finite_term(value) || (value.parts().1 <= 1200 && least_bit(value) >= -1400)
}

fn least_bit(value: Wide) -> i64 {
    let (coefficient, exponent) = value.parts();
    let significand = coefficient.to_bits() | (1_u64 << 52);
    exponent - 52 + i64::from(significand.trailing_zeros())
}

fn admitted(value: Wide) -> bool {
    value.parts().1.unsigned_abs() <= (i64::MAX - EXPONENT_MARGIN) as u64
}

/// Exact finite expansion of a rolling window and its removable IEEE values.
/// The queue stores wide values directly, including NaN payloads and signed zeros.
pub struct SlidingWideSum {
    window: usize,
    storage: usize,
    values: Vec<Wide>,
    head: usize,
    sum: WideSum,
    sparse: Option<SparseSum>,
    counts: Counts,
    next: Option<usize>,
}

/// A single reversible advance. Apply to its originating window in reverse
/// advance order, before resetting the window.
pub struct WideWindowUndo {
    old: Option<Wide>,
    head: usize,
    counts: Counts,
    compact: [Wide; COMPACT_TERMS],
    compact_len: Option<usize>,
    next: Option<usize>,
}

/// A pending reset. The old queue and node arena remain available until
/// commit. Dropping the reset restores them without copying.
pub struct WideWindowReset<'a> {
    window: &'a mut SlidingWideSum,
    previous: Option<SlidingWideSum>,
}

impl WideWindowReset<'_> {
    /// Borrow the empty state before publishing the reset.
    pub fn state(&self) -> &SlidingWideSum {
        self.window
    }

    /// Finish the reset and keep the old buffers for subsequent advances.
    pub fn commit(mut self) {
        let mut previous = self.previous.take().unwrap();
        previous.reset();
        *self.window = previous;
    }
}

impl Drop for WideWindowReset<'_> {
    fn drop(&mut self) {
        if let Some(previous) = self.previous.take() {
            *self.window = previous;
        }
    }
}

impl SlidingWideSum {
    /// Create an empty window for numerically bounded inputs.
    pub fn new(window: usize) -> Self {
        Self::try_new(window, usize::MAX).expect("wide window storage")
    }

    /// Maximum additional heap storage, including the compact expansion retained
    /// through promotion and the sparse update's temporary nodes.
    pub fn max_storage(window: usize) -> Option<usize> {
        Self::compact_storage(window)?.checked_add(SparseSum::max_bytes(window)?)
    }

    fn compact_storage(window: usize) -> Option<usize> {
        if window == 0 || window as u64 > MAX_COUNT {
            return None;
        }
        window.checked_mul(size_of::<Wide>())?.checked_add(COMPACT_BYTES)
    }

    /// Reserve an empty FIFO under a caller-supplied heap-byte limit.
    pub fn try_new(window: usize, storage: usize) -> Result<Self, WideWindowError> {
        let required = Self::compact_storage(window).ok_or(WideWindowError::Invalid)?;
        Self::max_storage(window).ok_or(WideWindowError::Invalid)?;
        if required > storage {
            return Err(WideWindowError::Memory);
        }
        let mut values = Vec::new();
        values.try_reserve_exact(window).map_err(|_| WideWindowError::Memory)?;
        let mut sum = WideSum::default();
        sum.try_reserve(WORK_TERMS).map_err(|_| WideWindowError::Memory)?;
        Ok(Self {
            window, storage, values, sum, head: 0, sparse: None, counts: Counts::default(), next: None,
        })
    }

    /// Add one value and discard the oldest when full.
    pub fn push(&mut self, value: Wide) {
        self.try_push(value).expect("wide window advance");
    }

    /// Add one float64 value without rescaling it.
    pub fn push_f64(&mut self, value: f64) {
        self.push(Wide::of(value));
    }

    /// Add one value under the storage limit, leaving the window unchanged on error.
    pub fn try_push(&mut self, value: Wide) -> Result<(), WideWindowError> {
        if !admitted(value) {
            return Err(WideWindowError::Invalid);
        }
        let old = self.oldest_if_full();
        self.prepare(value)?;
        self.update(old, value);
        if old.is_some() {
            self.values[self.head] = value;
            self.head = (self.head + 1) % self.window;
        } else {
            self.values.push(value);
        }
        charge(1);
        Ok(())
    }

    /// Advance and retain the old slot, counters, and compact rounding order.
    pub fn push_with_undo(&mut self, value: Wide) -> Result<WideWindowUndo, WideWindowError> {
        let mut compact = [Wide::default(); COMPACT_TERMS];
        let compact_len = self.sparse.is_none().then(|| {
            let words = self.sum.words_slice();
            compact[..words.len()].copy_from_slice(words);
            words.len()
        });
        let undo = WideWindowUndo {
            old: self.oldest_if_full(), head: self.head, counts: self.counts,
            compact, compact_len, next: self.next,
        };
        self.try_push(value)?;
        Ok(undo)
    }

    /// Undo one successful advance in place.
    pub fn undo(&mut self, undo: WideWindowUndo) {
        let incoming = if let Some(old) = undo.old {
            std::mem::replace(&mut self.values[undo.head], old)
        } else {
            self.values.pop().expect("advance to undo")
        };
        let outgoing = undo.old;
        if let Some(len) = undo.compact_len {
            self.sparse = None;
            self.sum.restore_words(&undo.compact[..len]);
        } else {
            self.update(Some(incoming), outgoing.unwrap_or_default());
        }
        self.counts = undo.counts;
        self.head = undo.head;
        self.next = undo.next;
    }

    fn oldest_if_full(&self) -> Option<Wide> {
        (self.len() == self.window).then(|| self.values[self.head])
    }

    #[cold]
    fn promote(&mut self) -> Result<(), WideWindowError> {
        let mut sparse = SparseSum::default();
        let storage = self.storage - Self::compact_storage(self.window).unwrap();
        for &term in self.sum.words_slice() {
            reserve_sparse(&mut sparse, self.window, storage)?;
            sparse.add(term);
        }
        reserve_sparse(&mut sparse, self.window, storage)?;
        self.sparse = Some(sparse);
        Ok(())
    }

    fn prepare(&mut self, value: Wide) -> Result<(), WideWindowError> {
        if let Some(sparse) = &mut self.sparse {
            let storage = self.storage - Self::compact_storage(self.window).unwrap();
            reserve_sparse(sparse, self.window, storage)
        } else if !fits_compact(value) {
            self.promote()
        } else {
            Ok(())
        }
    }

    fn update(&mut self, outgoing: Option<Wide>, incoming: Wide) {
        if let Some(value) = outgoing {
            self.counts.remove(value);
            self.add_finite(-value);
        }
        self.counts.add(incoming);
        self.add_finite(incoming);
    }

    fn add_finite(&mut self, value: Wide) {
        if !finite_term(value) {
            return;
        }
        if let Some(sparse) = &mut self.sparse {
            sparse.add(value);
        } else {
            if self.sum.word_count() == COMPACT_TERMS {
                self.sum.compress();
            }
            self.sum.add_bounded(value);
            debug_assert!(self.sum.word_count() <= COMPACT_TERMS);
        }
    }

    /// Bring the window to an indexed row, replaying only new rows or restarting
    /// at the tail after a gap at least as long as the window.
    pub fn step(&mut self, row: usize, at: impl FnMut(usize) -> Wide) {
        if self.next == Some(row + 1) {
            return;
        }
        let start = (row + 1).saturating_sub(self.window);
        let from = match self.next {
            Some(next) if (start..=row).contains(&next) => next,
            _ => {
                self.reset();
                start
            }
        };
        for value in (from..=row).map(at) {
            self.push(value);
        }
        self.next = Some(row + 1);
    }

    /// The finite expansion when the window's input domain fits compact storage.
    pub fn finite_expansion(&self) -> Option<&WideSum> {
        self.sparse.is_none().then_some(&self.sum)
    }

    /// Read the mean using the current window length and IEEE special values.
    pub fn mean(&self) -> Wide {
        self.read(self.len(), false)
    }

    /// Read the finite sum rounded once to an extended value.
    pub fn total(&self) -> Wide {
        self.read(1, false)
    }

    pub(super) fn ordered_mean(&self) -> Wide {
        self.read(self.len(), true)
    }

    fn read(&self, count: usize, ordered: bool) -> Wide {
        if self.counts.special.any() {
            Wide::of(self.counts.special.special())
        } else if self.is_empty() {
            Wide::of(0.0)
        } else if self.counts.negative_zero == self.len() {
            Wide::of(-0.0)
        } else if let Some(sparse) = &self.sparse {
            sparse.mean(count)
        } else if ordered {
            self.sum.ordered_mean(count)
        } else {
            self.sum.compact_mean::<{ COMPACT_TERMS + 4 }>(count)
        }
    }

    /// Whether the retained window has any infinite or NaN values.
    pub fn has_nonfinite(&self) -> bool {
        self.counts.special.any()
    }

    /// Number of values currently retained.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the window has received any values.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Discard the window and reuse its FIFO and expansion storage.
    pub fn reset(&mut self) {
        self.values.clear();
        self.head = 0;
        self.sum.restore_words(&[]);
        if let Some(sparse) = &mut self.sparse {
            sparse.clear();
        }
        self.counts = Counts::default();
        self.next = None;
    }

    /// Stage a reset while retaining the existing FIFO slots and exact sum.
    pub fn reset_with_undo(&mut self) -> WideWindowReset<'_> {
        let empty = Self {
            window: self.window, storage: self.storage, values: Vec::new(),
            head: 0, sum: WideSum::default(),
            sparse: self.sparse.as_ref().map(|_| SparseSum::default()),
            counts: Counts::default(), next: None,
        };
        let previous = std::mem::replace(self, empty);
        WideWindowReset { window: self, previous: Some(previous) }
    }
}

fn reserve_sparse(sparse: &mut SparseSum, window: usize, storage: usize) -> Result<(), WideWindowError> {
    if !sparse.reserve(window, storage).map_err(|_| WideWindowError::Memory)? {
        return Err(WideWindowError::Memory);
    }
    Ok(())
}
