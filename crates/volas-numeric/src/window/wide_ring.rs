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
use sparse::{EXPONENT_MARGIN, SparseCursor, SparseSum, SparseUndo, node_limit};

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

struct CompactUndo {
    terms: [Wide; COMPACT_TERMS],
    len: usize,
}

impl CompactUndo {
    fn capture(sum: &WideSum) -> Self {
        let words = sum.words_slice();
        let mut terms = [Wide::default(); COMPACT_TERMS];
        terms[..words.len()].copy_from_slice(words);
        Self { terms, len: words.len() }
    }

    fn swap(&mut self, sum: &mut WideSum) {
        let current = Self::capture(sum);
        sum.restore_words(&self.terms[..self.len]);
        *self = current;
    }
}

/// A single reversible advance. Exchange only with the originating window
/// when it is at one of the two adjacent endpoints. Undo a trial advance before
/// redoing the original one.
pub struct WideWindowUndo {
    cursor: Cursor,
    slot: usize,
    value: Wide,
    compact: Option<CompactUndo>,
    sparse: Option<SparseUndo>,
}

/// A reversible logical reset. Any intervening trial advances must be
/// recorded and reversed before exchanging the reset back.
pub struct WideWindowResetUndo {
    cursor: Cursor,
    compact: CompactUndo,
    sparse: SparseCursor,
}

/// A pending reset. Dropping it restores the previous logical state.
pub struct WideWindowReset<'a> {
    window: &'a mut SlidingWideSum,
    previous: Option<WideWindowResetUndo>,
}

impl WideWindowReset<'_> {
    /// Borrow the empty state before publishing the reset.
    pub fn state(&self) -> &SlidingWideSum {
        self.window
    }

    /// Finish the reset and keep the buffers for subsequent advances.
    pub fn commit(mut self) {
        self.previous = None;
    }
}

impl Drop for WideWindowReset<'_> {
    fn drop(&mut self) {
        if let Some(mut previous) = self.previous.take() {
            self.window.swap_reset(&mut previous);
        }
    }
}

impl SlidingWideSum {
    /// Create a window for unbudgeted numeric consumers. The compact domain
    /// needs no sparse allocation. First use of a wider value may grow the slab.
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
        window.checked_mul(size_of::<Wide>())?.checked_add(COMPACT_BYTES)
    }

    /// Reserve storage under a caller-supplied heap-byte limit. A limit of
    /// `max_storage(window)` covers every admitted input. Smaller reservations
    /// can refuse wide advances before updating the FIFO or its active sum.
    pub fn try_new(window: usize, storage: usize) -> Result<Self, WideWindowError> {
        let compact = Self::compact_storage(window).ok_or(WideWindowError::Invalid)?;
        let maximum = Self::max_storage(window).ok_or(WideWindowError::Invalid)?;
        let sparse_bytes = storage.min(maximum).checked_sub(compact).ok_or(WideWindowError::Memory)?;
        let mut values = Vec::new();
        values.try_reserve_exact(window).map_err(|_| WideWindowError::Memory)?;
        let mut sum = WideSum::default();
        sum.try_reserve(WORK_TERMS).map_err(|_| WideWindowError::Memory)?;
        let mut sparse = SparseSum::default();
        sparse.try_reserve_bytes(sparse_bytes).map_err(|_| WideWindowError::Memory)?;
        Ok(Self { window, values, sum, sparse, cursor: Cursor::default(), growth_limit: None })
    }

    /// Heap bytes retained by the FIFO, expansion and sparse slab.
    pub fn storage_bytes(&self) -> usize {
        self.values.capacity() * size_of::<Wide>() + COMPACT_BYTES + self.sparse.capacity_bytes()
    }

    /// Add one value and discard the oldest when full.
    pub fn push(&mut self, value: Wide) {
        self.try_push(value).expect("wide window advance");
    }

    /// Add one float64 value without rescaling it.
    pub fn push_f64(&mut self, value: f64) {
        self.push(Wide::of(value));
    }

    /// Add one value under the storage limit, leaving the active state unchanged on error.
    pub fn try_push(&mut self, value: Wide) -> Result<(), WideWindowError> {
        self.prepare(value)?;
        self.advance(value, None);
        Ok(())
    }

    /// Advance and retain the overwritten slot, expansion order and sparse
    /// node edits. With reserved storage, both advance and exchange allocate nothing.
    pub fn push_with_undo(&mut self, value: Wide) -> Result<WideWindowUndo, WideWindowError> {
        let was_sparse = self.sparse.is_active();
        self.prepare(value)?;
        let cursor = self.cursor;
        let slot = self.write_index();
        let old = self.values.get(slot).copied().unwrap_or_default();
        let compact = (!self.sparse.is_active()).then(|| CompactUndo::capture(&self.sum));
        let mut sparse = was_sparse.then(|| self.sparse.begin_edit());
        self.advance(value, sparse.as_mut());
        if !was_sparse && self.sparse.is_active() {
            sparse = Some(self.sparse.promotion_edit());
        }
        Ok(WideWindowUndo { cursor, slot, value: old, compact, sparse })
    }

    /// Undo one successful advance in place and retire the record.
    pub fn undo(&mut self, mut undo: WideWindowUndo) {
        self.swap_advance(&mut undo);
    }

    /// Exchange the FIFO and exact accumulator with the adjacent endpoint.
    /// A second exchange restores the original endpoint without replaying the input.
    pub fn swap_advance(&mut self, undo: &mut WideWindowUndo) {
        std::mem::swap(&mut self.values[undo.slot], &mut undo.value);
        std::mem::swap(&mut self.cursor, &mut undo.cursor);
        if let Some(compact) = &mut undo.compact {
            compact.swap(&mut self.sum);
        }
        if let Some(sparse) = &mut undo.sparse {
            self.sparse.swap_edit(sparse);
        }
        charge(1);
    }

    fn write_index(&self) -> usize {
        if self.len() == self.window { self.cursor.head } else { self.len() }
    }

    fn advance(&mut self, value: Wide, mut undo: Option<&mut SparseUndo>) {
        let slot = self.write_index();
        if self.len() == self.window {
            let outgoing = std::mem::replace(&mut self.values[slot], value);
            self.cursor.counts.remove(outgoing);
            self.add_finite(-outgoing, undo.as_deref_mut());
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
        self.add_finite(value, undo);
        charge(1);
    }

    #[cold]
    fn promote(&mut self) -> Result<(), WideWindowError> {
        for &term in self.sum.words_slice() {
            if let Err(error) = prepare_sparse(&mut self.sparse, self.growth_limit) {
                self.sparse.discard_promotion();
                return Err(error);
            }
            self.sparse.add(term, None);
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

    fn add_finite(&mut self, value: Wide, undo: Option<&mut SparseUndo>) {
        if !finite_term(value) {
            return;
        }
        if self.sparse.is_active() {
            self.sparse.add(value, undo);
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
        self.try_step(row, at).expect("wide window advance");
    }

    /// Advance using the ring's admitted allowance. A refused push leaves the
    /// cursor at that row so the caller can retry without duplicating terms.
    pub fn try_step(&mut self, row: usize, mut at: impl FnMut(usize) -> Wide) -> Result<(), WideWindowError> {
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
        if self.cursor.counts.special.any() {
            Wide::of(self.cursor.counts.special.special())
        } else if self.is_empty() {
            Wide::of(0.0)
        } else if self.cursor.counts.negative_zero == self.len() {
            Wide::of(-0.0)
        } else if self.sparse.is_active() {
            self.sparse.mean(count)
        } else if ordered {
            self.sum.ordered_mean(count)
        } else {
            self.sum.compact_mean::<{ COMPACT_TERMS + 4 }>(count)
        }
    }

    /// Whether the retained window has any infinite or NaN values.
    pub fn has_nonfinite(&self) -> bool {
        self.cursor.counts.special.any()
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

    /// Reset logically and retain the metadata needed to exchange the reset.
    /// Queue and node slots are untouched. Record intervening trial advances
    /// with `push_with_undo` so their writes can be undone before the exchange.
    pub fn reset_record(&mut self) -> WideWindowResetUndo {
        let cursor = std::mem::take(&mut self.cursor);
        let compact = CompactUndo::capture(&self.sum);
        self.sum.restore_words(&[]);
        let sparse = self.sparse.clear();
        WideWindowResetUndo { cursor, compact, sparse }
    }

    /// Exchange with the adjacent reset endpoint. Subsequent recorded advances
    /// must have been reversed and the record must belong to this window.
    pub fn swap_reset(&mut self, undo: &mut WideWindowResetUndo) {
        std::mem::swap(&mut self.cursor, &mut undo.cursor);
        undo.compact.swap(&mut self.sum);
        self.sparse.swap_cursor(&mut undo.sparse);
    }

    /// Stage a reset and automatically undo it unless it is committed.
    pub fn reset_with_undo(&mut self) -> WideWindowReset<'_> {
        let previous = Some(self.reset_record());
        WideWindowReset { window: self, previous }
    }
}

fn prepare_sparse(sparse: &mut SparseSum, growth_limit: Option<usize>) -> Result<(), WideWindowError> {
    if !sparse.prepare(growth_limit).map_err(|_| WideWindowError::Memory)? {
        return Err(WideWindowError::Memory);
    }
    Ok(())
}
