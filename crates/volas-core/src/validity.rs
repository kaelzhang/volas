//! Validity for every column dtype. A fully present column requires no bitmap.
//! A nullable column uses one bit per cell, with set bits marking present values.
//! Float NaN and infinity are values. Only the validity mask marks a cell missing.
//!
//! A mask is a **view**, under the same rule as the values it masks
//! (`buffer/shared.rs`): a clone is a snapshot of the bits it was taken with, and
//! the live mask appends past every snapshot in the same storage. Bits are packed
//! 64 to a word, so the rule is kept per word: every word but the last is full and
//! lives in a shared [`Buffer<u64>`] — a word a snapshot can read is never written
//! (a cell write there copies first, as for any value row) — and the last, partly
//! filled word is the one word both a snapshot and the next append touch, so each
//! view holds its own copy of it by value. A [`Validity`] keeps that small header
//! (the last word and the counts) behind an `Arc`, so a clone is a pointer bump; a
//! write through a header another view shares copies the header — the one shared
//! word, O(1) — and never the full words.

use std::sync::{Arc, OnceLock, atomic::{AtomicU64, Ordering}};
use crate::buffer::Buffer;
use crate::error::{Result, VolasError};

/// A packed validity mask: 1 bit per element, **set = present (valid)**, clear =
/// missing (`volas.NA`). Bits are stored LSB-first in `u64` words; bits beyond
/// `len` are kept clear so a popcount over every word counts exactly the present
/// values. The count of missing values is kept as the bits change, so reading it —
/// and a single-cell write — is O(1), never a popcount of the whole mask.
/// Cloning is O(1): the full words are shared (see the module docs).
/// Raw bitmap mutation is private to the owning crate.
///
/// ```compile_fail
/// use volas_core::Bitmap;
/// let mut bitmap = Bitmap::from_valid_iter(2, [false, false]).unwrap();
/// bitmap.set(63, true);
/// ```
#[derive(Clone, Debug)]
pub struct Bitmap {
    /// Every word but the last (`words_for(len) - 1` of them, none when empty): full
    /// words, shared by every view of this mask.
    full: Buffer<u64>,
    /// The last word — bits `64 * full.len()` to `len` — held by this view alone.
    last: u64,
    len: usize,
    /// The number of clear bits among the first `len`.
    nulls: usize,
    // A revision is needed only when a float view caches facts against these bits.
    fact_version: OnceLock<u64>,
    // A Column transaction may reserve a first mask before writing its hole.
    // Keep that capacity across replacement writes until append or cancellation.
    prepared: bool,
}

/// Words needed to hold `len` bits.
fn words_for(len: usize) -> usize {
    len.div_ceil(64)
}

impl Bitmap {
    /// A mask of `len` bits from all of its packed words (the last one included).
    fn from_words(mut words: Vec<u64>, len: usize, nulls: usize) -> Bitmap {
        debug_assert_eq!(words.len(), words_for(len));
        let last = words.pop().unwrap_or(0);
        Bitmap {
            full: Buffer::from_vec(words), last, len, nulls, fact_version: OnceLock::new(), prepared: false,
        }
    }

    /// An all-present mask of `len` bits (every value valid), admitted against
    /// host physical memory before allocating.
    pub fn all_valid(len: usize) -> Result<Bitmap> {
        let mut words = crate::reserve_rows(words_for(len), "validity words")?;
        fill_present(&mut words, len);
        Ok(Bitmap::from_words(words, len, 0))
    }

    /// Build from an iterator of `valid` flags (true = present), admitted against
    /// host physical memory before allocating.
    pub fn from_valid_iter(len: usize, valid: impl IntoIterator<Item = bool>) -> Result<Bitmap> {
        let words = crate::repeat_rows(0, words_for(len), "validity words")?;
        Ok(Bitmap::filled(words, len, valid))
    }

    /// The mask of `len` bits set from `valid` in `words`, the zeroed words covering it.
    fn filled(words: Vec<u64>, len: usize, valid: impl IntoIterator<Item = bool>) -> Bitmap {
        let mut builder = ValidityBuilder::new(words, len);
        builder.extend(valid);
        builder.into_bitmap()
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the mask covers no elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Word `w` of the mask (`w <= full.len()`): a shared full word, or this view's
    /// last word — one compare and select on the per-cell read.
    #[inline]
    fn word(&self, w: usize) -> u64 {
        debug_assert!(w <= self.full.len(), "validity word {w} is out of bounds for a mask of {} bits", self.len);
        self.full.get(w).copied().unwrap_or(self.last)
    }

    /// Whether element `i` is present (valid).
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.len()`.
    pub fn get(&self, i: usize) -> bool {
        assert!(i < self.len, "validity index {i} out of bounds for length {}", self.len);
        self.get_in_bounds(i)
    }

    #[inline]
    fn get_in_bounds(&self, i: usize) -> bool {
        debug_assert!(i < self.len);
        (self.word(i / 64) >> (i % 64)) & 1 == 1
    }

    /// Mark element `i` present (`valid = true`) or missing, keeping the missing
    /// count. `i` in bounds. The last word is this view's own; a full word is
    /// written in place unless a snapshot can read it, which copies first.
    pub(crate) fn set(&mut self, i: usize, valid: bool) {
        if self.get_in_bounds(i) == valid {
            return;
        }
        self.fact_version.take();
        let (w, bit) = (i / 64, 1u64 << (i % 64));
        if w == self.full.len() {
            self.last ^= bit;
        } else {
            self.full.put(w, self.full[w] ^ bit);
        }
        if valid {
            self.nulls -= 1;
        } else {
            self.nulls += 1;
        }
    }

    /// Storage identity of the bitmap (full-word pointer + inline trailing word).
    #[inline]
    pub(crate) fn identity(&self) -> (usize, u64) {
        (self.full.as_ptr() as usize, self.last)
    }

    /// Where the full words live (storage identity in tests).
    #[cfg(test)]
    pub(crate) fn words_ptr(&self) -> *const u64 {
        self.full.as_ptr()
    }

    /// Count of missing values (clear bits among the first `len`) — O(1).
    pub fn null_count(&self) -> usize {
        self.nulls
    }

    /// Grow by `count` missing (clear) bits — amortized O(count / 64): the bits past
    /// `len` are already clear, and a last word that fills up joins the full words,
    /// appended past every snapshot.
    fn grow_missing(&mut self, count: usize) {
        if count != 0 {
            self.fact_version.take();
        }
        self.len += count;
        self.nulls += count;
        let full = words_for(self.len).saturating_sub(1);
        if full > self.full.len() {
            self.full.extend_from_slice(&[self.last]);
            self.full.extend_repeated(0, full - self.full.len());
            self.last = 0;
        }
    }
}

/// Fill the empty `words` with the all-present words covering `len` bits, the
/// unused high bits of the final one clear so popcount == len.
fn fill_present(words: &mut Vec<u64>, len: usize) {
    words.resize(words_for(len), u64::MAX);
    if !len.is_multiple_of(64) {
        *words.last_mut().unwrap() = (1u64 << (len % 64)) - 1;
    }
}

/// Set bits across `words`, accumulated in `usize` — a bitmap may hold more than
/// `u32::MAX` rows, so a narrower accumulator would overflow.
fn present_bits<'a>(words: impl IntoIterator<Item = &'a u64>) -> usize {
    words.into_iter().map(|w| w.count_ones() as usize).sum()
}

impl PartialEq for Bitmap {
    /// Equal when the same length and the same present/missing pattern (unused
    /// high bits are always clear, so a plain word comparison is exact).
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.last == other.last && self.full == other.full
    }
}

/// A bitmap under construction from consecutive batches of validity flags.
pub struct ValidityBuilder {
    words: Vec<u64>,
    len: usize,
    written: usize,
}

impl ValidityBuilder {
    pub(crate) fn new(words: Vec<u64>, len: usize) -> Self {
        Self { words, len, written: 0 }
    }

    /// Append validity flags up to the admitted length, as in `Validity::from_valid_iter`.
    pub fn extend(&mut self, valid: impl IntoIterator<Item = bool>) {
        let mut written = self.written;
        for (i, present) in (written..self.len).zip(valid) {
            if present {
                self.words[i / 64] |= 1u64 << (i % 64);
            }
            written = i + 1;
        }
        self.written = written;
    }

    fn into_bitmap(self) -> Bitmap {
        let nulls = self.len - present_bits(&self.words);
        Bitmap::from_words(self.words, self.len, nulls)
    }

    /// Finish the mask. Any remaining entries are missing.
    pub fn finish(self) -> Validity {
        Validity::from_bitmap(self.into_bitmap())
    }
}

/// An optional validity mask. `None` (the dense default) means every value is
/// present with no allocation; `Some` carries a [`Bitmap`] with at least one
/// missing value, shared by clones until one of them writes (module docs). The invariant "`Some` ⇒ has a missing value" is upheld by the
/// constructors so equality and `has_nulls` stay cheap and canonical.
/// External writers use the checked [`set`](Self::set) operation; structural
/// growth is controlled by the owning column.
///
/// ```compile_fail
/// use volas_core::Validity;
/// let mut validity = Validity::from_valid_iter(2, [false, false]).unwrap();
/// validity.extend_missing(63, 1);
/// ```
#[derive(Clone, Debug, Default)]
pub struct Validity(Option<Arc<Bitmap>>);

impl Validity {
    pub(crate) fn allocated_bytes(&self) -> u128 {
        self.bitmap().map_or(0, |bitmap| {
            crate::column::capacity::buffer_allocated_bytes(&bitmap.full)
                + size_of::<u64>() as u128
        })
    }

    #[cfg(test)]
    pub(crate) fn all_missing(len: usize) -> Result<Self> {
        let mut budget = crate::MemoryBudget::host_default();
        let (plan, slot) = crate::MaterializationPlan::single(
            "validity words",
            len,
            crate::BufferKind::Overhead {
                bytes: crate::ValiditySpec::Bitmap { rows: len }.bytes(),
            },
        );
        let mut admitted = plan.admit(&mut budget)?;
        let out = admitted.alloc_validity_all_missing(slot, len)?;
        admitted.finish();
        Ok(out)
    }

    pub(crate) fn from_all_missing_words(words: Vec<u64>, len: usize) -> Self {
        Self::from_bitmap(Bitmap::from_words(words, len, len))
    }

    pub(crate) fn from_present_suffix_words(mut words: Vec<u64>, len: usize, missing: usize) -> Self {
        let word = missing / 64;
        words[..word].fill(0);
        words[word] &= u64::MAX << (missing % 64);
        if !len.is_multiple_of(64) {
            *words.last_mut().unwrap() &= u64::MAX >> (64 - len % 64);
        }
        Self::from_bitmap(Bitmap::from_words(words, len, missing))
    }

    pub(crate) fn from_valid_words_iter(
        words: Vec<u64>,
        len: usize,
        valid: impl IntoIterator<Item = bool>,
    ) -> Self {
        Self::from_bitmap(Bitmap::filled(words, len, valid))
    }
    /// A fully-present (dense) validity — no allocation.
    pub fn dense() -> Validity {
        Validity(None)
    }

    /// Wrap a bitmap, collapsing an all-present one back to dense so the dense
    /// fast path is always taken when there are no missing values.
    pub fn from_bitmap(bm: Bitmap) -> Validity {
        if bm.null_count() == 0 {
            Validity(None)
        } else {
            Validity(Some(Arc::new(bm)))
        }
    }

    /// Build from an iterator of `valid` flags (a flag past its end is missing);
    /// dense when all are present. Nothing is allocated until the first missing
    /// flag: a mask without a hole never exists, so a result with no missing value
    /// holds no bitmap at any point. The words are admitted against host physical
    /// memory before allocating.
    pub fn from_valid_iter(len: usize, valid: impl IntoIterator<Item = bool>) -> Result<Validity> {
        let mut valid = valid.into_iter();
        let mut present = 0;
        let mut exhausted = false;
        while present < len {
            match valid.next() {
                Some(true) => present += 1,
                Some(false) => break,
                None => {
                    exhausted = true;
                    break;
                }
            }
        }
        if present == len {
            return Ok(Validity::dense());
        }
        // Rows `..present` are present and row `present` is the first hole.
        let mut words = crate::repeat_rows(0, words_for(len), "validity words")?;
        words[..present / 64].fill(u64::MAX);
        if !present.is_multiple_of(64) {
            words[present / 64] = (1u64 << (present % 64)) - 1;
        }
        let mut builder = ValidityBuilder { words, len, written: present + 1 };
        if !exhausted {
            builder.extend(valid);
        }
        Ok(builder.finish())
    }

    /// Whether element `i` is present. A standalone dense mask has no length
    /// and reports every position as present. Use [`crate::Column::is_valid`]
    /// to check a position against its column even when the mask is dense.
    ///
    /// # Panics
    ///
    /// Panics if a backing bitmap exists and `i` is outside its length.
    pub fn is_valid(&self, i: usize) -> bool {
        self.0.as_ref().is_none_or(|bm| bm.get(i))
    }

    /// Read a cell whose bounds the owning column has established.
    #[inline]
    pub(crate) fn is_valid_in_bounds(&self, i: usize) -> bool {
        match &self.0 {
            None => true,
            Some(bm) => bm.get_in_bounds(i),
        }
    }

    /// Set element `i`'s presence in place (one cell). Dense stays dense when
    /// marking present; a bitmap is materialized only when a first missing value is
    /// introduced. `len` is the column length, needed to size that fresh bitmap.
    /// Rejects an out-of-bounds index or a bitmap of another length without changing the mask.
    pub fn set(&mut self, i: usize, len: usize, valid: bool) -> Result<()> {
        if !self.covers(len) {
            return Err(VolasError::Shape(format!("validity mask does not cover {len} values")));
        }
        if i >= len {
            return Err(VolasError::Index(format!("validity index {i} out of bounds for length {len}")));
        }
        if self.0.is_none() {
            return if valid { Ok(()) } else { self.materialize_missing(i, len) };
        }
        self.set_in_bounds(i, len, valid);
        Ok(())
    }

    /// Update a cell whose bounds and mask length the owning column established.
    pub(crate) fn set_in_bounds(&mut self, i: usize, len: usize, valid: bool) {
        match &mut self.0 {
            None => {
                if !valid {
                    self.materialize_missing_in_bounds(i, len);
                }
            }
            Some(arc) => {
                // Filling the last hole empties the mask, so it re-collapses to
                // dense — preserving the "Some ⇒ has a missing value" invariant that
                // `has_nulls` / `null_count` / `PartialEq` / the NA-aware export paths
                // rely on. The bitmap keeps its missing count, so this is O(1).
                let bm = Arc::make_mut(arc);
                bm.set(i, valid);
                if bm.null_count() == 0 && !bm.prepared {
                    self.0 = None;
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn materialize_missing(&mut self, i: usize, len: usize) -> Result<()> {
        let mut bm = Bitmap::all_valid(len)?;
        bm.set(i, false);
        self.0 = Some(Arc::new(bm));
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn materialize_missing_in_bounds(&mut self, i: usize, len: usize) {
        self.materialize_missing(i, len).expect("column length fits validity bitmap");
    }

    /// Bytes [`prepare_growth`](Self::prepare_growth) will require for its full-word
    /// storage (`0` when no bitmap allocation or growth is needed).
    pub(crate) fn growth_bytes(&self, len: usize, added: usize, missing: bool) -> Result<u128> {
        if self.0.is_none() && !missing {
            return Ok(0);
        }
        let total = len.checked_add(added).ok_or_else(crate::column::capacity::capacity_error)?;
        let full = words_for(total).saturating_sub(1);
        if let Some(arc) = &self.0 {
            let cur = arc.full.len();
            let add = full.saturating_sub(cur);
            if Arc::strong_count(arc) > 1 {
                // `Arc::make_mut` will clone `arc.full`, so the allocation will no longer
                // be uniquely owned even if `arc.full` currently has a single owner.
                return arc.full.growth_bytes_after_clone(cur, add);
            }
            return arc.full.growth_bytes(cur, add);
        }
        let target = crate::materialization::growth_capacity(words_for(len), full + 1);
        Ok((target as u128).saturating_mul(std::mem::size_of::<u64>() as u128))
    }

    /// Bytes [`prepare_scatter`](Self::prepare_scatter) will require to make bits
    /// from `from` on exclusively writable (`0` when already writable).
    pub(crate) fn scatter_growth_bytes(&self, len: usize, from: usize, missing: bool) -> Result<u128> {
        if self.0.is_none() && !missing {
            return Ok(0);
        }
        if let Some(arc) = &self.0 {
            let cur = arc.full.len();
            let word = (from / 64).min(cur);
            if Arc::strong_count(arc) > 1 {
                return arc.full.growth_bytes_after_clone(word, 0);
            }
            return arc.full.growth_bytes(word, 0);
        }
        Ok((words_for(len) as u128).saturating_mul(std::mem::size_of::<u64>() as u128))
    }

    /// Fallibly make bits from `from` on exclusively writable without publishing
    /// a 0-null bitmap on `self`: when `self` is already masked its full words
    /// are made exclusive in place; when dense and `missing` is true, returns a
    /// staged all-valid `Arc<Bitmap>` ready to install in O(1) at commit.
    pub(crate) fn stage_scatter(&mut self, len: usize, from: usize, missing: bool) -> Result<Option<Arc<Bitmap>>> {
        let bytes = self.scatter_growth_bytes(len, from, missing)?;
        let mut budget = crate::MemoryBudget::host_default();
        let (plan, slot) = crate::MaterializationPlan::single(
            "validity words",
            len,
            crate::BufferKind::Overhead { bytes },
        );
        let mut admitted = plan.admit(&mut budget)?;
        let out = self.stage_scatter_admitted(len, from, missing, &mut admitted, slot)?;
        admitted.finish();
        Ok(out)
    }

    pub(crate) fn stage_scatter_admitted(
        &mut self,
        len: usize,
        from: usize,
        missing: bool,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Option<Arc<Bitmap>>> {
        if self.0.is_none() && !missing {
            return Ok(None);
        }
        if let Some(arc) = &mut self.0 {
            let word = (from / 64).min(arc.full.len());
            let bitmap = Arc::make_mut(arc);
            bitmap.full.try_reserve_from_admitted(word, 0, admitted, slot)?;
            return Ok(None);
        }
        let target = words_for(len);
        admitted.claim_external(slot, (target as u128).saturating_mul(std::mem::size_of::<u64>() as u128));
        let mut words = Vec::new();
        words.try_reserve_exact(target).map_err(crate::column::capacity::allocation_error)?;
        fill_present(&mut words, len);
        let mut bitmap = Bitmap::from_words(words, len, 0);
        bitmap.prepared = true;
        Ok(Some(Arc::new(bitmap)))
    }

    /// Install a bitmap staged by [`stage_scatter`](Self::stage_scatter) or mark
    /// an already-exclusive bitmap prepared for a multi-write commit without allocating.
    pub(crate) fn install_staged(&mut self, staged: Option<Arc<Bitmap>>) {
        if let Some(arc) = staged {
            self.0 = Some(arc);
        } else if let Some(bm) = self.0.as_mut().and_then(Arc::get_mut) {
            bm.prepared = true;
        }
    }

    /// Fallibly prepare bits from `from` on in place (for immediate single-call writes).
    pub(crate) fn prepare_scatter(&mut self, len: usize, from: usize, missing: bool) -> Result<()> {
        let staged = self.stage_scatter(len, from, missing)?;
        self.install_staged(staged);
        Ok(())
    }
    #[cfg(test)]
    pub(crate) fn prepare_growth(&mut self, len: usize, added: usize, missing: bool) -> Result<()> {
        let bytes = self.growth_bytes(len, added, missing)?;
        let mut budget = crate::MemoryBudget::host_default();
        let (plan, slot) = crate::MaterializationPlan::single(
            "validity words",
            len.saturating_add(added),
            crate::BufferKind::Overhead { bytes },
        );
        let mut admitted = plan.admit(&mut budget)?;
        self.prepare_growth_admitted(len, added, missing, &mut admitted, slot)?;
        admitted.finish();
        Ok(())
    }

    /// Reserve a possible first missing bit, keeping all existing bits intact: room
    /// for the full words `added` more bits make, past every snapshot of the mask.
    /// An all-present prepared bitmap is private to the column transaction.
    pub(crate) fn prepare_growth_admitted(
        &mut self,
        len: usize,
        added: usize,
        missing: bool,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<()> {
        if self.0.is_none() && !missing { return Ok(()); }
        let total = len.checked_add(added).ok_or_else(crate::column::capacity::capacity_error)?;
        let full = words_for(total).saturating_sub(1);
        if let Some(arc) = &mut self.0 {
            let bitmap = Arc::make_mut(arc);
            bitmap
                .full
                .try_reserve_from_admitted(bitmap.full.len(), full.saturating_sub(bitmap.full.len()), admitted, slot)?;
            bitmap.prepared = true;
            return Ok(());
        }
        let target = crate::materialization::growth_capacity(words_for(len), full + 1);
        admitted.claim_external(slot, (target as u128).saturating_mul(std::mem::size_of::<u64>() as u128));
        let mut words = Vec::new();
        words.try_reserve(target).map_err(crate::column::capacity::allocation_error)?;
        fill_present(&mut words, len);
        let mut bitmap = Bitmap::from_words(words, len, 0);
        bitmap.prepared = true;
        self.0 = Some(Arc::new(bitmap));
        Ok(())
    }

    pub(crate) fn finish_growth(&mut self) {
        if let Some(b) = self.0.as_mut().and_then(Arc::get_mut) { b.prepared = false; }
        if self.0.as_ref().is_some_and(|b| b.nulls == 0) { self.0 = None; }
    }

    /// Append prepared validity bits without a temporary per-row flags vector.
    pub(crate) fn append_from(&mut self, len: usize, source: &Self, rows: std::ops::Range<usize>) {
        if self.0.is_none() && !source.has_nulls() { return; }
        let count = rows.len();
        let bitmap = Arc::make_mut(
            self.0.get_or_insert_with(|| Arc::new(Bitmap::all_valid(len).expect("admitted column length"))),
        );
        bitmap.grow_missing(count);
        for (offset, row) in rows.enumerate() { if source.is_valid_in_bounds(row) { bitmap.set(len + offset, true); } }
        self.finish_growth();
    }

    /// Grow the mask of a `len`-value column by `count` missing values, in place
    /// past every snapshot of it: amortized O(count / 64); a dense mask materializes
    /// its bitmap once (O(len / 64)). No-op for `count == 0`.
    pub(crate) fn extend_missing(&mut self, len: usize, count: usize) {
        if count == 0 {
            return;
        }
        match &mut self.0 {
            Some(arc) => {
                debug_assert_eq!(arc.len(), len, "the mask covers the column");
                Arc::make_mut(arc).grow_missing(count)
            }
            None => {
                let mut bm = Bitmap::all_valid(len).expect("admitted column length");
                bm.grow_missing(count);
                self.0 = Some(Arc::new(bm));
            }
        }
        self.finish_growth();
    }

    /// Whether this validity masks exactly `len` values: a dense validity fits every
    /// length; a bitmap must cover `len` bits — a shorter one would read past its
    /// end, a longer one would count missing values the column does not have.
    pub fn covers(&self, len: usize) -> bool {
        self.0.as_ref().is_none_or(|bm| bm.len() == len)
    }

    /// Whether any value is missing (cheap: dense ⇒ false).
    pub fn has_nulls(&self) -> bool {
        self.0.is_some()
    }

    /// Identify the exact view of the validity bits for the buffer's fact memo.
    /// All-present views share revision zero. If the revision space is exhausted,
    /// new revisions simply do not memoize.
    pub(crate) fn fact_version(&self) -> Option<u64> {
        let Some(bitmap) = self.bitmap().filter(|bitmap| bitmap.nulls != 0) else {
            return Some(0);
        };
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let version = *bitmap.fact_version.get_or_init(|| {
            NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| {
                (id < (u64::MAX >> crate::buffer::FLOAT_FACT_BITS)).then_some(id + 1)
            }).unwrap_or(0)
        });
        (version != 0).then_some(version)
    }

    /// Number of missing values (dense ⇒ 0).
    pub fn null_count(&self) -> usize {
        self.0.as_ref().map_or(0, |bm| bm.null_count())
    }

    /// Borrow the backing bitmap, if any (`None` when dense).
    pub fn bitmap(&self) -> Option<&Bitmap> {
        self.0.as_deref()
    }

    /// Debug-build layout check (compiled out of release builds): a bitmap covers
    /// exactly the `len` values it masks, and `Some` holds at least one missing value
    /// (the canonical form `has_nulls` / equality / the exports rely on).
    #[cfg(debug_assertions)]
    pub(crate) fn debug_check(&self, len: usize, column: &str) {
        if let Some(bm) = &self.0 {
            assert_eq!(bm.len(), len, "validity of {column:?} covers the wrong length");
            assert!(bm.null_count() > 0, "validity of {column:?} is a bitmap without a hole");
        }
    }

    /// Combined validity of two equal-length columns: present only where **both**
    /// are present — the missing-value rule for a binary op (`x ∘ NA = NA`).
    pub fn and(&self, other: &Validity) -> Result<Validity> {
        match (&self.0, &other.0) {
            (None, None) => Ok(Validity::dense()),
            // One side dense ⇒ the other's holes win (a `Some` already has a hole).
            (Some(a), None) | (None, Some(a)) => Ok(Validity(Some(Arc::clone(a)))),
            (Some(a), Some(b)) => {
                let n = a.len();
                Validity::from_valid_iter(n, (0..n).map(|i| a.get(i) && b.get(i)))
            }
        }
    }

    /// Gather present-flags at `idx` (fancy indexing / dropna). Dense stays dense.
    pub fn take(&self, idx: &[usize]) -> Result<Validity> {
        self.take_indices(idx.iter().copied())
    }

    pub(crate) fn take_indices(&self, rows: impl ExactSizeIterator<Item = usize>) -> Result<Validity> {
        match &self.0 {
            None => Ok(Validity::dense()),
            Some(bm) => Validity::from_valid_iter(rows.len(), rows.map(|i| bm.get(i))),
        }
    }

    pub(crate) fn take_indices_admitted(
        &self,
        rows: impl ExactSizeIterator<Item = usize>,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Validity> {
        match &self.0 {
            None => Ok(Validity::dense()),
            Some(bm) => admitted.alloc_validity_from_iter(slot, rows.len(), rows.map(|i| bm.get(i))),
        }
    }

    /// Present-flags over `[start, end)` (slicing). Dense stays dense.
    pub fn slice(&self, start: usize, end: usize) -> Result<Validity> {
        match &self.0 {
            None => Ok(Validity::dense()),
            Some(bm) => Validity::from_valid_iter(end - start, (start..end).map(|i| bm.get(i))),
        }
    }

    pub(crate) fn slice_admitted(
        &self,
        start: usize,
        end: usize,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Validity> {
        match &self.0 {
            None => Ok(Validity::dense()),
            Some(bm) => admitted.alloc_validity_from_iter(slot, end - start, (start..end).map(|i| bm.get(i))),
        }
    }
}

impl PartialEq for Validity {
    /// Dense compares equal to an all-present bitmap (the constructors keep
    /// `Some` non-trivial, so in practice this reduces to comparing patterns).
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (None, None) => true,
            (Some(a), Some(b)) => a == b,
            // Constructors collapse all-present to `None`, so a `Some` here has a
            // missing value and can never equal a dense `None`.
            (Some(_), None) | (None, Some(_)) => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn take_gathers_mask_bits_in_the_requested_order() {
        assert_eq!(Validity::dense().take(&[0, 1]).unwrap(), Validity::dense());
        let mask = Validity::from_valid_iter(3, [true, false, true]).unwrap();
        let taken = mask.take(&[2, 1, 0, 1]).unwrap();
        assert_eq!(taken.null_count(), 2);
        assert!(taken.is_valid(0) && !taken.is_valid(1) && taken.is_valid(2) && !taken.is_valid(3));
    }

    #[test]
    fn present_bit_count_holds_past_u32_max() {
        // 2^26 full words = 2^32 present bits (a 2^32-row all-valid bitmap), without
        // allocating the 512 MiB bitmap itself.
        let words = std::iter::repeat_n(&u64::MAX, 1 << 26);
        assert_eq!(present_bits(words), 1usize << 32);
    }

    #[test]
    fn checked_validity_writes_preserve_counts_and_reject_invalid_positions() {
        let mut validity = Validity::from_valid_iter(2, [false, false]).unwrap();
        let before = validity.clone();
        assert_eq!(validity.set(63, 2, true), Err(VolasError::Index(
            "validity index 63 out of bounds for length 2".into()
        )));
        assert_eq!(validity, before);
        assert_eq!(validity.set(0, 3, true), Err(VolasError::Shape(
            "validity mask does not cover 3 values".into()
        )));
        assert_eq!(validity, before);
        let column = crate::Column::i64_with(vec![1, 2], validity).unwrap();
        assert_eq!(column.count(), (0..2).filter(|&i| column.is_valid(i)).count());
        assert_eq!(column.null_count(), 2);

        let mut dense = Validity::dense();
        for (position, length) in [(0, 0), (3, 3)] {
            assert!(matches!(dense.set(position, length, false), Err(VolasError::Index(_))));
            assert!(dense.bitmap().is_none());
        }
        let mut changed = before.clone();
        changed.set(0, 2, true).unwrap();
        assert_eq!((changed.null_count(), before.null_count()), (1, 2));
        assert!(changed.is_valid(0) && !before.is_valid(0));
    }

    #[test]
    fn validity_set_cell_in_place() {
        let mut v = Validity::dense();
        v.set(1, 3, true).unwrap(); // dense + still present -> stays dense (no allocation)
        assert!(!v.has_nulls());
        v.set(1, 3, false).unwrap(); // first missing value -> materialize a bitmap
        assert!(v.has_nulls());
        assert!(!v.is_valid(1) && v.is_valid(0));
        v.set(1, 3, true).unwrap(); // Some(bitmap) branch -> back to present
        assert!(v.is_valid(1));
        // Clearing the LAST hole re-collapses to dense: the `Some ⇒ has a
        // missing value` invariant holds, so has_nulls/null_count stay canonical.
        assert!(!v.has_nulls() && v.bitmap().is_none() && v.null_count() == 0);
    }

    #[test]
    fn validity_set_collapses_only_on_last_hole() {
        // Two holes: filling one stays Some (still a hole); filling the second
        // re-collapses to dense. A no-op set-present must not collapse spuriously.
        let mut v = Validity::from_valid_iter(4, [true, false, true, false]).unwrap();
        assert_eq!(v.null_count(), 2);
        v.set(3, 4, true).unwrap(); // fill one hole -> still Some (idx 1 missing)
        assert!(v.has_nulls() && v.null_count() == 1);
        v.set(0, 4, true).unwrap(); // no-op set-present (already valid) -> stays Some
        assert!(v.has_nulls() && v.null_count() == 1);
        v.set(1, 4, true).unwrap(); // fill the last hole -> collapse to dense
        assert!(!v.has_nulls() && v.bitmap().is_none());
    }

    #[test]
    fn bitmap_get_set_and_null_count() {
        let mut bm = Bitmap::all_valid(70).unwrap(); // spans two words
        assert_eq!(bm.len(), 70);
        assert!(!bm.is_empty());
        assert_eq!(bm.null_count(), 0);
        assert!(bm.get(0) && bm.get(69));
        bm.set(3, false);
        bm.set(64, false);
        assert!(!bm.get(3) && !bm.get(64));
        assert_eq!(bm.null_count(), 2);
        bm.set(3, true);
        assert!(bm.get(3));
        assert_eq!(bm.null_count(), 1);
    }

    #[test]
    fn bitmap_keeps_its_missing_count_as_bits_change() {
        let mut bm = Bitmap::from_valid_iter(130, (0..130).map(|i| i % 7 != 0)).unwrap();
        assert_eq!(bm.null_count(), 19);
        bm.set(0, false); // already missing: unchanged
        bm.set(1, true); // already present: unchanged
        assert_eq!(bm.null_count(), 19);
        bm.set(0, true);
        bm.set(129, false);
        bm.set(128, false);
        assert_eq!(bm.null_count(), 20);
        bm.grow_missing(70);
        assert_eq!((bm.len(), bm.null_count()), (200, 90));
        let words: Vec<u64> = (0..words_for(bm.len())).map(|w| bm.word(w)).collect();
        assert_eq!(bm.null_count(), bm.len() - present_bits(&words));
    }

    #[test]
    fn bitmap_null_count_past_u32() {
        // 2^32 present bits (512 MiB): the popcount must not wrap a 32-bit
        // accumulator (release reported 2^32 nulls, debug panicked).
        let n = 1usize << 32;
        let mut bm = Bitmap::all_valid(n + 1).unwrap();
        assert_eq!(bm.null_count(), 0);
        bm.set(n, false);
        assert_eq!(bm.null_count(), 1);
    }

    #[test]
    fn bitmap_empty_and_full_word_boundary() {
        assert!(Bitmap::all_valid(0).unwrap().is_empty());
        // exactly 64 bits: no partial-word masking, popcount == len
        assert_eq!(Bitmap::all_valid(64).unwrap().null_count(), 0);
    }

    #[test]
    fn bitmap_from_valid_iter_and_eq() {
        let a = Bitmap::from_valid_iter(3, [true, false, true]).unwrap();
        let b = Bitmap::from_valid_iter(3, [true, false, true]).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.null_count(), 1);
        assert!(!a.get(1));
        assert_ne!(a, Bitmap::from_valid_iter(3, [true, true, true]).unwrap());
        assert_ne!(a, Bitmap::from_valid_iter(2, [true, false]).unwrap()); // length differs
    }

    #[test]
    fn validity_dense_is_all_valid() {
        let v = Validity::dense();
        assert!(!v.has_nulls());
        assert_eq!(v.null_count(), 0);
        assert!(v.is_valid(0) && v.is_valid(999));
        assert!(v.bitmap().is_none());
    }

    #[test]
    fn validity_collapses_all_present_to_dense() {
        // an all-present bitmap becomes dense (None)
        let v = Validity::from_valid_iter(3, [true, true, true]).unwrap();
        assert!(!v.has_nulls());
        assert!(v.bitmap().is_none());
        // a bitmap with a hole stays Some
        let v = Validity::from_valid_iter(3, [true, false, true]).unwrap();
        assert!(v.has_nulls());
        assert_eq!(v.null_count(), 1);
        assert!(!v.is_valid(1) && v.is_valid(0));
        assert!(v.bitmap().is_some());
    }

    #[test]
    fn validity_from_bitmap_and_default() {
        assert_eq!(Validity::default(), Validity::dense());
        let v = Validity::from_bitmap(Bitmap::all_valid(4).unwrap());
        assert!(!v.has_nulls()); // collapsed to dense
    }

    #[test]
    fn validity_eq() {
        let dense = Validity::dense();
        let holed = Validity::from_valid_iter(2, [true, false]).unwrap();
        assert_eq!(dense, Validity::dense());
        assert_eq!(holed, Validity::from_valid_iter(2, [true, false]).unwrap());
        assert_ne!(dense, holed);
        assert_ne!(holed, dense);
        assert_ne!(holed, Validity::from_valid_iter(2, [false, true]).unwrap());
    }

    #[test]
    fn validity_and_combines_holes() {
        let dense = Validity::dense();
        let a = Validity::from_valid_iter(3, [true, false, true]).unwrap();
        let b = Validity::from_valid_iter(3, [true, true, false]).unwrap();
        assert_eq!(dense.and(&dense).unwrap(), Validity::dense()); // both dense
        assert_eq!(dense.and(&a).unwrap(), a); // dense ∧ holed -> holed
        assert_eq!(a.and(&dense).unwrap(), a); // holed ∧ dense -> holed
        // hole from either side wins
        assert_eq!(a.and(&b).unwrap(), Validity::from_valid_iter(3, [true, false, false]).unwrap());
    }

    #[test]
    fn validity_and_bitmap_constructors_refuse_lengths_past_host_memory() {
        let host = crate::host_memory();
        let over_words = usize::try_from(host / 8).unwrap() + 1;
        let over_bits = over_words.saturating_mul(64);
        for len in [over_bits, usize::MAX] {
            assert!(matches!(Bitmap::all_valid(len), Err(VolasError::Memory(m)) if m.contains("physical memory")));
            assert!(matches!(Bitmap::from_valid_iter(len, std::iter::empty()), Err(VolasError::Memory(m)) if m.contains("physical memory")));
            assert!(matches!(Validity::from_valid_iter(len, std::iter::empty()), Err(VolasError::Memory(m)) if m.contains("physical memory")));
            assert!(matches!(Validity::all_missing(len), Err(VolasError::Memory(m)) if m.contains("physical memory")));
            let mut dense = Validity::dense();
            assert!(matches!(dense.set(0, len, false), Err(VolasError::Memory(m)) if m.contains("physical memory")));
            assert!(!dense.has_nulls());
        }
    }
}

#[cfg(test)]
#[path = "validity/tests_views.rs"]
mod tests_views;

#[cfg(test)]
mod growth_spare_tests {
    use super::*;
    #[test]
    fn append_reserves_a_shared_bitmap_copy_for_another_full_word() {
        let len = 64;
        let added = 65;
        let snapshot = Validity::from_valid_iter(len, (0..len).map(|i| i != 0)).unwrap();
        let mut mask = snapshot.clone();
        // The append requires two full words, past the original allocation's tail room.
        mask.prepare_growth(len, added, true).unwrap();
        mask.extend_missing(len, added);

        assert_eq!(mask.bitmap().unwrap().len(), len + added);
        assert_eq!(mask.null_count(), 1 + added);
        assert!(mask.is_valid(len - 1));
        assert!(!mask.is_valid(len));
        assert_eq!(snapshot.bitmap().unwrap().len(), len);
        assert_eq!(snapshot.null_count(), 1);
    }

    #[test]
    fn shared_and_first_masks_keep_the_next_words_spare() {
        let sparse = Validity::from_valid_iter(512, (0..512).map(|i| i != 0)).unwrap();
        let snapshot = sparse.clone();
        // A shared mask grows past its snapshot in place, by amortized steps: a long
        // run of appends moves its words only a logarithmic number of times.
        let mut shared = sparse.clone();
        let mut moves = std::collections::HashSet::new();
        for len in 512..512 + 64 * 64 {
            shared.prepare_growth(len, 1, true).unwrap();
            shared.extend_missing(len, 1);
            moves.insert(shared.bitmap().unwrap().words_ptr());
        }
        assert!(moves.len() <= 8, "mask growth must retain the next words' spare: {} moves", moves.len());
        assert_eq!(shared.null_count(), 1 + 64 * 64);
        // A first mask is created with growth spare past the word it needs.
        let mut first = Validity::dense();
        first.prepare_growth(512, 1, true).unwrap();
        assert!(first.bitmap().unwrap().full.capacity() >= words_for(577) - 1, "mask growth must retain the next word's spare");
        for mut mask in [sparse, first] {
            let nulls = mask.null_count();
            mask.prepare_growth(512, 1, true).unwrap();
            mask.extend_missing(512, 1);
            assert_eq!(mask.null_count(), nulls + 1);
            assert!(!mask.is_valid(512));
        }
        assert_eq!(snapshot.bitmap().unwrap().len(), 512);
        assert_eq!(snapshot.null_count(), 1);
    }
}

#[cfg(test)]
mod slice_tests {
    use super::Validity;

    #[test]
    fn an_all_missing_validity_marks_every_requested_cell() {
        let mask = Validity::all_missing(2).unwrap();
        assert_eq!(mask.null_count(), 2);
        assert!(!mask.is_valid(0) && !mask.is_valid(1));
    }

    #[test]
    fn slicing_validity_preserves_holes_and_shifts_their_positions() {
        let mask = Validity::from_valid_iter(3, [true, false, true]).unwrap();
        let selected = mask.slice(1, 3).unwrap();
        assert_eq!(selected.null_count(), 1);
        assert!(!selected.is_valid(0) && selected.is_valid(1));
        assert_eq!(Validity::dense().slice(1, 3).unwrap(), Validity::dense());
    }
}
