//! Exact sums over a retained FIFO, with resumable numeric state.

#[cfg(test)]
mod codec;
mod indexed;
mod sparse;
#[cfg(test)]
mod tests;

pub use indexed::SlidingWideSums;

use std::mem::size_of;

use crate::wide::{Wide, WideExpansion, WideSum};
use crate::{SpillBudget, SpillExhausted};

use super::{charge, shifted::NonFinite};
#[cfg(any(test, volas_test_work))]
use sparse::node_limit;
use sparse::{SparseSum, EXPONENT_MARGIN};

const COMPACT_TERMS: usize = 64;
const WORK_TERMS: usize = COMPACT_TERMS + 1;
const MAX_COUNT: u64 = 1 << f64::MANTISSA_DIGITS;
const COMPACT_BYTES: usize = WORK_TERMS * size_of::<Wide>();

/// A numeric state could not be admitted or its storage could not be reserved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WideWindowError {
    Invalid,
    Memory,
    Capacity,
    Allocation(usize),
}

impl From<SpillExhausted> for WideWindowError {
    fn from(_: SpillExhausted) -> Self {
        Self::Memory
    }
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

#[derive(Clone, Copy, Default)]
struct Cursor {
    len: usize,
    head: usize,
    counts: Counts,
    next: Option<usize>,
}

/// Exact finite expansion of a rolling window and its removable IEEE values.
/// The queue stores wide values directly, including NaN payloads and signed zeros.
pub struct SlidingWideSum {
    window: usize,
    values: Vec<Wide>,
    cursor: Cursor,
    sum: WideSum,
    sparse: SparseSum,
    growth_limit: Option<usize>,
}

impl SlidingWideSum {
    /// Create a window for unbudgeted test consumers. The compact domain
    /// needs no sparse allocation. First use of a wider value may grow the slab.
    #[cfg(any(test, volas_test_work))]
    pub fn new(window: usize) -> Self {
        let compact = Self::compact_storage(window).expect("wide window capacity");
        let mut ring = Self::try_new(window, compact).expect("wide window storage");
        ring.growth_limit = node_limit(window);
        ring
    }

    /// Maximum additional heap storage, including a sparse update's temporary
    /// nodes. Undo records have fixed inline size and are priced separately.
    pub fn max_storage(window: usize) -> Option<usize> {
        Self::compact_storage(window)?.checked_add(SparseSum::max_bytes(window)?)
    }

    /// Heap bytes for a domain proved to remain compact.
    pub fn compact_storage(window: usize) -> Option<usize> {
        if window == 0 || window as u64 > MAX_COUNT {
            return None;
        }
        window
            .checked_mul(size_of::<Wide>())?
            .checked_add(COMPACT_BYTES)
    }

    /// Reserve storage under a caller-supplied heap-byte limit. A limit of
    /// `max_storage(window)` covers every admitted input. Smaller reservations
    /// can refuse wide advances before updating the FIFO or its active sum.
    pub fn try_new(window: usize, storage: usize) -> Result<Self, WideWindowError> {
        if window == 0 || window as u64 > MAX_COUNT {
            return Err(WideWindowError::Invalid);
        }
        let compact = Self::compact_storage(window).ok_or(WideWindowError::Capacity)?;
        let maximum = Self::max_storage(window).ok_or(WideWindowError::Capacity)?;
        std::alloc::Layout::array::<Wide>(window).map_err(|_| WideWindowError::Capacity)?;
        let sparse_bytes = storage
            .min(maximum)
            .checked_sub(compact)
            .ok_or(WideWindowError::Memory)?;
        if sparse_bytes > isize::MAX as usize {
            return Err(WideWindowError::Capacity);
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(window)
            .map_err(|_| WideWindowError::Allocation(window))?;
        let mut sum = WideSum::default();
        sum.try_reserve(WORK_TERMS).map_err(|_| WideWindowError::Allocation(WORK_TERMS))?;
        let mut sparse = SparseSum::default();
        sparse.try_reserve_bytes(sparse_bytes).map_err(|_| WideWindowError::Allocation(sparse_bytes))?;
        Ok(Self {
            window,
            values,
            sum,
            sparse,
            cursor: Cursor::default(),
            growth_limit: None,
        })
    }

    /// Heap bytes retained by the FIFO, expansion and sparse slab.
    pub fn storage_bytes(&self) -> usize {
        self.values.capacity() * size_of::<Wide>() + COMPACT_BYTES + self.sparse.capacity_bytes()
    }

    /// Add one value under the storage limit, leaving the active state unchanged on error.
    pub fn try_push(&mut self, value: Wide) -> Result<(), WideWindowError> {
        self.prepare(value)?;
        self.advance(value);
        Ok(())
    }

    fn write_index(&self) -> usize {
        if self.len() == self.window {
            self.cursor.head
        } else {
            self.len()
        }
    }

    fn advance(&mut self, value: Wide) {
        let slot = self.write_index();
        if self.len() == self.window {
            let outgoing = std::mem::replace(&mut self.values[slot], value);
            self.cursor.counts.remove(outgoing);
            self.add_finite(-outgoing);
            self.cursor.head = (slot + 1) % self.window;
        } else {
            if let Some(entry) = self.values.get_mut(slot) {
                *entry = value;
            } else {
                self.values.push(value);
            }
            self.cursor.len += 1;
        }
        self.cursor.counts.add(value);
        self.add_finite(value);
        charge(1);
    }

    #[cold]
    fn promote(&mut self) -> Result<(), WideWindowError> {
        for &term in self.sum.words_slice() {
            if let Err(error) = prepare_sparse(&mut self.sparse, self.growth_limit) {
                self.sparse.discard_promotion();
                return Err(error);
            }
            self.sparse.add(term);
        }
        if let Err(error) = prepare_sparse(&mut self.sparse, self.growth_limit) {
            self.sparse.discard_promotion();
            return Err(error);
        }
        self.sparse.activate();
        Ok(())
    }

    fn prepare(&mut self, value: Wide) -> Result<(), WideWindowError> {
        if !admitted(value) {
            return Err(WideWindowError::Invalid);
        }
        if self.sparse.is_active() {
            prepare_sparse(&mut self.sparse, self.growth_limit)
        } else if !fits_compact(value) {
            self.promote()
        } else {
            Ok(())
        }
    }

    fn add_finite(&mut self, value: Wide) {
        if !finite_term(value) {
            return;
        }
        if self.sparse.is_active() {
            self.sparse.add(value);
        } else {
            if self.sum.word_count() == COMPACT_TERMS {
                self.sum.compress();
            }
            self.sum.add_bounded(value);
            debug_assert!(self.sum.word_count() <= COMPACT_TERMS);
        }
    }

    /// Advance using the ring's admitted allowance. A refused push leaves the
    /// cursor at that row so the caller can retry without duplicating terms.
    pub fn try_step(
        &mut self,
        row: usize,
        mut at: impl FnMut(usize) -> Wide,
    ) -> Result<(), WideWindowError> {
        let end = row.checked_add(1).ok_or(WideWindowError::Invalid)?;
        if self.cursor.next == Some(end) {
            return Ok(());
        }
        let start = end.saturating_sub(self.window);
        let from = match self.cursor.next {
            Some(next) if (start..=row).contains(&next) => next,
            _ => {
                self.reset();
                start
            }
        };
        for i in from..end {
            self.try_push(at(i))?;
            self.cursor.next = Some(i + 1);
        }
        Ok(())
    }

    /// The finite expansion when the window's input domain fits compact storage.
    pub fn finite_expansion(&self) -> Option<&WideSum> {
        (!self.sparse.is_active()).then_some(&self.sum)
    }

    /// Read the mean using the current window length and IEEE special values.
    pub fn mean(&self) -> Wide {
        self.read(self.len())
    }

    /// Read the finite sum rounded once to an extended value.
    pub fn total(&self) -> Wide {
        self.read(1)
    }

    /// Single-rounded `f64` mean of the retained window under `budget`, avoiding
    /// intermediate 53-bit `Wide` rounding when the quotient falls in the subnormal range.
    pub(super) fn ordered_mean_f64(&self, budget: Option<&SpillBudget>) -> Result<f64, SpillExhausted> {
        if self.cursor.counts.special.any() {
            Ok(self.cursor.counts.special.special())
        } else if self.is_empty() {
            Ok(0.0)
        } else if self.cursor.counts.negative_zero == self.len() {
            Ok(-0.0)
        } else if self.sparse.is_active() {
            let wide = self.sparse.mean(self.len());
            if (-1076..=-1023).contains(&wide.parts().1) {
                let mut exact = WideExpansion::with_budget(budget);
                for &v in &self.values[..self.len()] {
                    if v.is_finite() && !v.is_zero() {
                        exact.try_add_bounded(v)?;
                    }
                }
                exact.compress();
                exact.try_divided_by_wide_in(Wide::of(self.len() as f64), budget)
            } else {
                Ok(wide.value())
            }
        } else {
            self.sum.try_divided_by_wide_in(Wide::of(self.len() as f64), budget)
        }
    }

    fn read(&self, count: usize) -> Wide {
        if self.cursor.counts.special.any() {
            Wide::of(self.cursor.counts.special.special())
        } else if self.is_empty() {
            Wide::of(0.0)
        } else if self.cursor.counts.negative_zero == self.len() {
            Wide::of(-0.0)
        } else if self.sparse.is_active() {
            self.sparse.mean(count)
        } else {
            self.sum.compact_mean::<{ COMPACT_TERMS + 4 }>(count)
        }
    }

    /// Number of values currently retained.
    pub fn len(&self) -> usize {
        self.cursor.len
    }

    /// Whether the window has received any values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Discard the window and reuse its FIFO and expansion storage.
    pub fn reset(&mut self) {
        self.cursor = Cursor::default();
        self.sum.restore_words(&[]);
        self.sparse.clear();
    }
}

fn prepare_sparse(
    sparse: &mut SparseSum,
    growth_limit: Option<usize>,
) -> Result<(), WideWindowError> {
    sparse.prepare(growth_limit)?;
    Ok(())
}
