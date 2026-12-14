//! Validity for every column dtype. A fully present column requires no bitmap.
//! A nullable column uses a packed mask or an inline missing-prefix range.
//! Float NaN and infinity are values. Only the validity mask marks a cell missing.
//!
//! A mask is a **view**, under the same rule as the values it masks
//! (`buffer/shared.rs`): a clone is a snapshot of the bits it was taken with, and
//! the live mask appends past every snapshot in the same storage. Materialized
//! masks keep all words in a shared [`Buffer<u64>`], so exports can borrow them.
//! Growing masks keep the last word in the view's header so an append or forming
//! row write only copies a word when snapshots are held. Writes to a buffer word
//! a snapshot or export can read copy the buffer first.

use std::sync::{Arc, OnceLock, atomic::{AtomicU64, Ordering}};
use crate::buffer::Buffer;
use crate::error::{Result, VolasError};

mod selection;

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
    /// All packed words, or all but the last for a growing mask.
    full: Buffer<u64>,
    /// The growing mask's last word, zero when all words live in the buffer.
    last: u64,
    len: usize,
    /// The number of clear bits among the first `len`.
    nulls: usize,
    // A revision is needed only when a float view caches facts against these bits.
    fact_version: OnceLock<u64>,
    // A Column transaction may reserve a first mask before writing its hole.
    // Keep that capacity across replacement writes until append or cancellation.
    prepared: bool,
    // A live cache reserves validity for its next append cycle even when
    // all its currently visible cells are present.
    keep_capacity: bool,
}

/// Words needed to hold `len` bits.
pub(crate) const fn words_for(len: usize) -> usize {
    len.div_ceil(64)
}

impl Bitmap {
    pub(crate) const SHARED_BYTES: usize = size_of::<Self>() + 2 * size_of::<usize>();
    /// A mask of `len` bits from all of its packed words (the last one included).
    fn from_words(words: Vec<u64>, len: usize, nulls: usize) -> Bitmap {
        debug_assert_eq!(words.len(), words_for(len));
        Bitmap {
            full: Buffer::from_vec(words), last: 0, len, nulls, fact_version: OnceLock::new(),
            prepared: false, keep_capacity: false,
        }
    }

    fn split_tail(&mut self) {
        if self.len != 0 && self.full.len() == words_for(self.len) {
            let tail = self.full.len() - 1;
            self.last = self.full[tail];
            self.full.truncate(tail);
        }
    }

    fn tail_bytes(&self) -> u128 {
        if self.full.len() < words_for(self.len) { size_of::<u64>() as u128 } else { 0 }
    }

    /// Buffer range and spare needed to grow after moving the final word inline.
    fn growth_range(&self, total: usize) -> Option<(usize, usize)> {
        let prefix = if self.len.is_multiple_of(64) {
            self.full.len()
        } else {
            self.len / 64
        };
        let target = words_for(total).saturating_sub(1);
        (target > prefix).then(|| (prefix, target.saturating_sub(self.full.len())))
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

    /// Word `w` of the mask: a shared buffer word, or this view's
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
    /// count. `i` in bounds. An inline word is this view's own; a buffer word is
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
        if count == 0 {
            return;
        }
        self.fact_version.take();
        if !self.len.is_multiple_of(64) {
            self.split_tail();
        }
        let inline = self.full.len() < words_for(self.len);
        self.len += count;
        self.nulls += count;
        let full = words_for(self.len).saturating_sub(1);
        if full > self.full.len() {
            if inline {
                self.full.extend_from_slice(&[self.last]);
                self.last = 0;
            }
            self.full.extend_repeated(0, full - self.full.len());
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
        self.len == other.len && if self.full.len() == other.full.len() {
            self.last == other.last && self.full == other.full
        } else {
            (0..words_for(self.len)).all(|w| self.word(w) == other.word(w))
        }
    }
}

/// A bitmap under construction from consecutive batches of validity flags.
pub struct ValidityBuilder {
    words: Vec<u64>,
    len: usize,
    written: usize,
}

#[derive(Clone, Copy, Debug)]
struct MissingPrefix {
    len: usize,
    missing: usize,
}

impl MissingPrefix {
    fn fill(self, words: &mut Vec<u64>) {
        fill_present(words, self.len);
        let full = self.missing / 64;
        words[..full].fill(0);
        if let Some(word) = words.get_mut(full) {
            *word &= u64::MAX << (self.missing % 64);
        }
    }
}

#[derive(Debug, Default)]
enum ValidityStorage {
    #[default]
    Dense,
    Packed(Arc<Bitmap>),
    Prefix(MissingPrefix),
}

/// Read-only view of a nullable mask, whether packed or stored as a prefix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BitmapView<'a>(&'a Validity);

impl BitmapView<'_> {
    /// Number of cells covered by the mask.
    pub fn len(self) -> usize {
        self.0.covered_len().expect("bitmap view has an extent")
    }

    /// Whether the mask covers no cells.
    pub fn is_empty(self) -> bool { self.len() == 0 }

    /// Whether the specified cell is present. Panics outside the mask's extent.
    pub fn get(self, i: usize) -> bool { self.0.is_valid(i) }

    /// Number of missing cells covered by the mask.
    pub fn null_count(self) -> usize { self.0.null_count() }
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

/// An optional validity mask tracking which cells in a column are present (`true`)
/// or missing (`false`).
///
/// An all-valid mask allocates no bitmap storage; once a mask contains at least one
/// missing cell, its storage is shared copy-on-write across clones.
#[derive(Debug, Default)]
pub struct Validity(ValidityStorage);

impl Clone for Validity {
    fn clone(&self) -> Self {
        match &self.0 {
            ValidityStorage::Packed(bitmap) if !bitmap.keep_capacity || bitmap.nulls != 0 => {
                Self(ValidityStorage::Packed(Arc::clone(bitmap)))
            }
            ValidityStorage::Prefix(prefix) => Self(ValidityStorage::Prefix(*prefix)),
            _ => Self::dense(),
        }
    }
}

impl Validity {
    /// Encode missing cells in an owned export buffer, preserving all valid values.
    ///
    /// Panics if a nullable mask and the output have different lengths.
    #[doc(hidden)]
    pub fn fill_missing<T: Copy>(&self, values: &mut [T], fill: T) {
        match &self.0 {
            ValidityStorage::Dense => {}
            ValidityStorage::Prefix(prefix) => {
                assert_eq!(values.len(), prefix.len);
                values[..prefix.missing].fill(fill);
            }
            ValidityStorage::Packed(bitmap) => {
                assert_eq!(values.len(), bitmap.len());
                let mut remaining = bitmap.null_count();
                for (word, chunk) in values.chunks_mut(64).enumerate() {
                    if remaining == 0 { break; }
                    let mut missing = !bitmap.word(word) & (u64::MAX >> (64 - chunk.len()));
                    if missing == u64::MAX {
                        chunk.fill(fill);
                        remaining -= 64;
                    } else {
                        remaining -= missing.count_ones() as usize;
                        while missing != 0 {
                            chunk[missing.trailing_zeros() as usize] = fill;
                            missing &= missing - 1;
                        }
                    }
                }
            }
        }
    }

    fn packed(&self) -> Option<&Arc<Bitmap>> {
        match &self.0 {
            ValidityStorage::Packed(bitmap) => Some(bitmap),
            _ => None,
        }
    }

    fn packed_mut(&mut self) -> Option<&mut Arc<Bitmap>> {
        match &mut self.0 {
            ValidityStorage::Packed(bitmap) => Some(bitmap),
            _ => None,
        }
    }

    fn covered_len(&self) -> Option<usize> {
        match &self.0 {
            ValidityStorage::Dense => None,
            ValidityStorage::Packed(bitmap) => Some(bitmap.len()),
            ValidityStorage::Prefix(prefix) => Some(prefix.len),
        }
    }

    pub(crate) fn allocated_bytes(&self) -> u128 {
        self.packed().map_or(0, |bitmap| {
            bitmap.full.allocated_bytes() + bitmap.tail_bytes()
        })
    }

    /// Physical owners of the inline word and the heap-backed full words.
    pub(crate) fn resident_words(&self) -> Option<(usize, &Buffer<u64>, u128, bool)> {
        self.packed().map(|bitmap| {
            (Arc::as_ptr(bitmap) as usize, &bitmap.full, bitmap.tail_bytes(), Arc::strong_count(bitmap) > 1)
        })
    }

    #[cfg(test)]
    pub(crate) fn all_missing(len: usize) -> Result<Self> {
        crate::materialization::with_single_admitted(
            "validity words",
            len,
            crate::BufferKind::Overhead {
                bytes: crate::ValiditySpec::Bitmap { rows: len }.bytes(),
            },
            |admitted, slot| admitted.alloc_validity_all_missing(slot, len),
        )
    }

    pub(crate) fn from_all_missing_words(words: Vec<u64>, len: usize) -> Self {
        Self::from_bitmap(Bitmap::from_words(words, len, len))
    }

    pub(crate) fn missing_prefix(len: usize, missing: usize) -> Self {
        let missing = missing.min(len);
        if missing == 0 { return Self::dense(); }
        Self(ValidityStorage::Prefix(MissingPrefix { len, missing }))
    }

    pub(crate) fn has_inline_missing_prefix(&self) -> bool {
        matches!(self.0, ValidityStorage::Prefix(_))
    }

    pub(crate) fn from_valid_words_iter(
        words: Vec<u64>,
        len: usize,
        valid: impl IntoIterator<Item = bool>,
    ) -> Self {
        Self::from_bitmap(Bitmap::filled(words, len, valid))
    }
    /// A fully-present (dense) validity — no allocation.
    #[doc(hidden)]
    pub fn dense() -> Validity {
        Validity(ValidityStorage::Dense)
    }

    /// Wrap a bitmap, collapsing an all-present one back to dense so the dense
    /// fast path is always taken when there are no missing values.
    #[doc(hidden)]
    pub fn from_bitmap(bm: Bitmap) -> Validity {
        if bm.null_count() == 0 {
            Self::dense()
        } else {
            Self(ValidityStorage::Packed(Arc::new(bm)))
        }
    }

    /// Build from an iterator of `valid` flags (a flag past its end is missing);
    /// dense when all are present. Nothing is allocated until the first missing
    /// flag: a mask without a hole never exists, so a result with no missing value
    /// holds no bitmap at any point. The words are admitted against host physical
    /// memory before allocating.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Shape`] if `valid` yields fewer than `len` items, or
    /// [`VolasError::Memory`] if bitmap storage exceeds the host memory budget.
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
    /// Panics if a nullable mask exists and `i` is outside its length.
    pub fn is_valid(&self, i: usize) -> bool {
        match &self.0 {
            ValidityStorage::Dense => true,
            ValidityStorage::Packed(bitmap) if bitmap.keep_capacity && bitmap.nulls == 0 => true,
            ValidityStorage::Packed(bitmap) => bitmap.get(i),
            ValidityStorage::Prefix(prefix) => {
                assert!(i < prefix.len, "validity index {i} out of bounds for length {}", prefix.len);
                i >= prefix.missing
            }
        }
    }

    /// Read a cell whose bounds the owning column has established.
    #[inline]
    pub(crate) fn is_valid_in_bounds(&self, i: usize) -> bool {
        match &self.0 {
            ValidityStorage::Dense => true,
            ValidityStorage::Packed(bm) => bm.get_in_bounds(i),
            ValidityStorage::Prefix(prefix) => i >= prefix.missing,
        }
    }

    /// Set element `i`'s presence in place (one cell). Dense stays dense when
    /// marking present; a bitmap is materialized only when a first missing value is
    /// introduced. `len` is the column length, needed to size that fresh bitmap.
    /// Rejects an out-of-bounds index or a bitmap of another length without changing the mask.
    #[doc(hidden)]
    pub fn set(&mut self, i: usize, len: usize, valid: bool) -> Result<()> {
        if !self.covers(len) {
            return Err(VolasError::Shape(format!("validity mask does not cover {len} values")));
        }
        crate::bounds::check_pos(i, len, "validity index")?;
        if self.is_unmasked_storage() {
            return if valid { Ok(()) } else { self.materialize_missing(i, len) };
        }
        if let ValidityStorage::Prefix(prefix) = self.0 {
            if self.is_valid_in_bounds(i) == valid { return Ok(()); }
            if valid && i + 1 == prefix.missing {
                *self = Self::missing_prefix(len, i);
                return Ok(());
            }
            if !valid && i == prefix.missing {
                *self = Self::missing_prefix(len, i + 1);
                return Ok(());
            }
            self.prepare_scatter(len, i, !valid)?;
            self.set_in_bounds(i, len, valid);
            self.finish_growth();
            return Ok(());
        }
        self.set_in_bounds(i, len, valid);
        Ok(())
    }

    /// Update a cell whose bounds and mask length the owning column established.
    pub(crate) fn set_in_bounds(&mut self, i: usize, len: usize, valid: bool) {
        match &mut self.0 {
            ValidityStorage::Dense => {
                if !valid {
                    self.materialize_missing_in_bounds(i, len);
                }
            }
            ValidityStorage::Packed(arc) => {
                // Filling the last hole empties the mask, so it re-collapses to
                // dense — preserving the "Some ⇒ has a missing value" invariant that
                // `has_nulls` / `null_count` / `PartialEq` / the NA-aware export paths
                // rely on. The bitmap keeps its missing count, so this is O(1).
                let bm = Arc::make_mut(arc);
                bm.set(i, valid);
                if bm.null_count() == 0 && !bm.prepared && !bm.keep_capacity {
                    self.0 = ValidityStorage::Dense;
                }
            }
            ValidityStorage::Prefix(_) => self.set(i, len, valid).expect("column length fits validity bitmap"),
        }
    }

    #[cold]
    #[inline(never)]
    fn materialize_missing(&mut self, i: usize, len: usize) -> Result<()> {
        let mut bm = Bitmap::all_valid(len)?;
        bm.set(i, false);
        self.0 = ValidityStorage::Packed(Arc::new(bm));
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
        if self.is_unmasked_storage() && !missing {
            return Ok(0);
        }
        let total = len.checked_add(added)
            .ok_or_else(|| crate::materialization::capacity_overflow("validity words"))?;
        let full = words_for(total).saturating_sub(1);
        if let Some(arc) = self.packed() {
            let Some((from, add)) = arc.growth_range(total) else { return Ok(0); };
            if Arc::strong_count(arc) > 1 {
                // `Arc::make_mut` will clone `arc.full`, so the allocation will no longer
                // be uniquely owned even if `arc.full` currently has a single owner.
                return arc.full.growth_bytes_after_clone(from, add);
            }
            return arc.full.growth_bytes(from, add);
        }
        let target = crate::materialization::growth_capacity(words_for(len), full + 1);
        Ok(self.new_bitmap_bytes(target))
    }

    /// Bytes [`prepare_scatter`](Self::prepare_scatter) will require to make bits
    /// from `from` on exclusively writable (`0` when already writable).
    pub(crate) fn scatter_growth_bytes(&self, len: usize, from: usize, missing: bool) -> Result<u128> {
        self.scatter_growth_bytes_with(len, from, missing, false)
    }

    /// Bytes [`stage_scatter_admitted`](Self::stage_scatter_admitted) will require
    /// on a clone of `self` (where any packed `Arc<Bitmap>` is guaranteed shared).
    pub(crate) fn scatter_growth_bytes_after_clone(&self, len: usize, from: usize, missing: bool) -> Result<u128> {
        self.scatter_growth_bytes_with(len, from, missing, true)
    }

    fn scatter_growth_bytes_with(&self, len: usize, from: usize, missing: bool, cloned: bool) -> Result<u128> {
        if self.is_unmasked_storage() && !missing {
            return Ok(0);
        }
        if let Some(arc) = self.packed() {
            let cur = arc.full.len();
            let word = (from / 64).min(cur);
            if cloned || Arc::strong_count(arc) > 1 {
                return arc.full.growth_bytes_after_clone(word, 0)
                    .map(|bytes| bytes + arc.tail_bytes());
            }
            return arc.full.growth_bytes(word, 0);
        }
        Ok(self.new_bitmap_bytes(words_for(len)))
    }

    fn new_bitmap_bytes(&self, words: usize) -> u128 {
        let owners = if self.has_inline_missing_prefix() {
            Buffer::<u64>::VEC_OWNER_BYTES + Bitmap::SHARED_BYTES
        } else {
            0
        };
        words as u128 * size_of::<u64>() as u128 + owners as u128
    }

    fn build_writable_bitmap(&self, mut words: Vec<u64>, len: usize) -> Bitmap {
        let missing = if let ValidityStorage::Prefix(prefix) = self.0 {
            debug_assert_eq!(prefix.len, len);
            prefix.fill(&mut words);
            prefix.missing
        } else {
            fill_present(&mut words, len);
            0
        };
        let mut bitmap = Bitmap::from_words(words, len, missing);
        bitmap.prepared = true;
        bitmap
    }

    /// Fallibly make bits from `from` on exclusively writable without publishing
    /// a 0-null bitmap on `self`: when `self` is already masked its full words
    /// are made exclusive in place; when dense and `missing` is true, returns a
    /// staged all-valid `Arc<Bitmap>` ready to install in O(1) at commit.
    pub(crate) fn stage_scatter(&mut self, len: usize, from: usize, missing: bool) -> Result<Option<Arc<Bitmap>>> {
        let bytes = self.scatter_growth_bytes(len, from, missing)?;
        crate::materialization::with_single_admitted(
            "validity words",
            len,
            crate::BufferKind::Overhead { bytes },
            |admitted, slot| self.stage_scatter_admitted(len, from, missing, admitted, slot),
        )
    }

    pub(crate) fn stage_scatter_admitted(
        &mut self,
        len: usize,
        from: usize,
        missing: bool,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Option<Arc<Bitmap>>> {
        if self.is_unmasked_storage() && !missing {
            return Ok(None);
        }
        if let Some(arc) = self.packed_mut() {
            let word = (from / 64).min(arc.full.len());
            if Arc::strong_count(arc) > 1 {
                admitted.claim_external(slot, arc.tail_bytes());
            }
            let bitmap = Arc::make_mut(arc);
            bitmap.full.try_reserve_from_admitted(word, 0, admitted, slot)?;
            return Ok(None);
        }
        let target = words_for(len);
        admitted.claim_external(slot, self.new_bitmap_bytes(target));
        let mut words = Vec::new();
        words
            .try_reserve_exact(target)
            .map_err(|_| crate::materialization::reservation_error(target, "validity words"))?;
        Ok(Some(Arc::new(self.build_writable_bitmap(words, len))))
    }

    /// Install a bitmap staged by [`stage_scatter`](Self::stage_scatter) or mark
    /// an already-exclusive bitmap prepared for a multi-write commit without allocating.
    pub(crate) fn install_staged(&mut self, staged: Option<Arc<Bitmap>>) {
        if let Some(arc) = staged {
            self.0 = ValidityStorage::Packed(arc);
        } else if let Some(bm) = self.packed_mut().and_then(Arc::get_mut) {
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
        crate::materialization::with_single_admitted(
            "validity words",
            len.saturating_add(added),
            crate::BufferKind::Overhead { bytes },
            |admitted, slot| self.prepare_growth_admitted(len, added, missing, admitted, slot),
        )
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
        if self.is_unmasked_storage() && !missing { return Ok(()); }
        let total = len.checked_add(added)
            .ok_or_else(|| crate::materialization::capacity_overflow("validity words"))?;
        let full = words_for(total).saturating_sub(1);
        if let Some(arc) = self.packed_mut() {
            let bitmap = Arc::make_mut(arc);
            if let Some((from, add)) = bitmap.growth_range(total) {
                bitmap.full.try_reserve_from_admitted(from, add, admitted, slot)?;
            }
            bitmap.prepared = true;
            return Ok(());
        }
        let target = crate::materialization::growth_capacity(words_for(len), full + 1);
        admitted.claim_external(slot, self.new_bitmap_bytes(target));
        let mut words = Vec::new();
        words
            .try_reserve_exact(target)
            .map_err(|_| crate::materialization::reservation_error(target, "validity words"))?;
        let mut bitmap = self.build_writable_bitmap(words, len);
        bitmap.split_tail();
        self.0 = ValidityStorage::Packed(Arc::new(bitmap));
        Ok(())
    }

    pub(crate) fn finish_growth(&mut self) {
        if let Some(b) = self.packed_mut().and_then(Arc::get_mut) { b.prepared = false; }
        if self.packed().is_some_and(|b| b.nulls == 0 && !b.keep_capacity) {
            self.0 = ValidityStorage::Dense;
        }
    }

    /// Append prepared validity bits without a temporary per-row flags vector.
    pub(crate) fn append_from(&mut self, len: usize, source: &Self, rows: std::ops::Range<usize>) {
        if self.is_unmasked_storage() && !source.has_nulls() { return; }
        let count = rows.len();
        if count == 0 {
            self.finish_growth();
            return;
        }
        let bitmap = self.bitmap_for_append(len);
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
        self.bitmap_for_append(len).grow_missing(count);
        self.finish_growth();
    }

    fn bitmap_for_append(&mut self, len: usize) -> &mut Bitmap {
        if self.is_unmasked_storage() {
            let bitmap = Bitmap::all_valid(len).expect("admitted column length");
            self.0 = ValidityStorage::Packed(Arc::new(bitmap));
        } else if self.has_inline_missing_prefix() {
            self.prepare_scatter(len, len, false).expect("admitted column length");
        }
        let arc = self.packed_mut().expect("bitmap prepared for append");
        debug_assert_eq!(arc.len(), len, "the mask covers the column");
        Arc::make_mut(arc)
    }

    /// Whether this validity masks exactly `len` values: a dense validity fits every
    /// length; a bitmap must cover `len` bits — a shorter one would read past its
    /// end, a longer one would count missing values the column does not have.
    #[doc(hidden)]
    pub fn covers(&self, len: usize) -> bool {
        self.covered_len().is_none_or(|extent| extent == len)
    }

    /// Whether any value is missing (cheap: dense ⇒ false).
    #[doc(hidden)]
    pub fn has_nulls(&self) -> bool {
        self.null_count() != 0
    }

    pub(crate) fn is_unmasked_storage(&self) -> bool {
        matches!(self.0, ValidityStorage::Dense)
    }

    /// Identify the exact view of the validity bits for the buffer's fact memo.
    /// All-present views share revision zero. If the revision space is exhausted,
    /// new revisions simply do not memoize.
    pub(crate) fn fact_version(&self) -> Option<u64> {
        // Facts belong to a fixed-length value view. For that length the
        // prefix size uniquely determines the validity pattern. Use odd
        // versions for prefixes and even versions for mutable bitmaps.
        if let ValidityStorage::Prefix(prefix) = self.0 {
            return (prefix.missing as u64).checked_mul(2)?.checked_add(1);
        }
        let Some(bitmap) = self.packed().filter(|bitmap| bitmap.nulls != 0) else {
            return Some(0);
        };
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let version = *bitmap.fact_version.get_or_init(|| {
            NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| {
                (id < (crate::buffer::MAX_FACT_VERSION >> 1)).then_some(id + 1)
            }).unwrap_or(0)
        });
        (version != 0).then_some(version * 2)
    }

    /// Number of missing values (dense ⇒ 0).
    #[doc(hidden)]
    pub fn null_count(&self) -> usize {
        match &self.0 {
            ValidityStorage::Dense => 0,
            ValidityStorage::Packed(bitmap) => bitmap.null_count(),
            ValidityStorage::Prefix(prefix) => prefix.missing,
        }
    }

    /// View the nullable mask without materializing a prefix into packed words.
    #[doc(hidden)]
    pub fn bitmap(&self) -> Option<BitmapView<'_>> {
        match &self.0 {
            ValidityStorage::Prefix(_) => Some(BitmapView(self)),
            ValidityStorage::Packed(bitmap) if !bitmap.keep_capacity || bitmap.nulls != 0 => Some(BitmapView(self)),
            _ => None,
        }
    }

    /// Complete packed validity at bit zero, with LSB-first bits set for present
    /// rows and all unused tail bits clear. A buffer keepalive freezes its words
    /// across later appends and writes. Dense masks, inline missing prefixes and
    /// masks with a separated last word have no contiguous buffer to borrow.
    #[doc(hidden)]
    pub fn contiguous_words(&self) -> Option<&Buffer<u64>> {
        let bitmap = self.packed()?;
        (bitmap.nulls != 0 && bitmap.full.len() == words_for(bitmap.len)).then_some(&bitmap.full)
    }

    pub(crate) fn identity(&self) -> Option<(usize, u64)> {
        match &self.0 {
            // A packed mask's u64 buffer always has an aligned pointer.
            ValidityStorage::Prefix(prefix) => Some((1, prefix.missing as u64)),
            ValidityStorage::Packed(bitmap) if !bitmap.keep_capacity || bitmap.nulls != 0 => Some(bitmap.identity()),
            _ => None,
        }
    }

    /// Debug-build layout check (compiled out of release builds): a bitmap covers
    /// exactly the `len` values it masks, and `Some` holds at least one missing value
    /// (the canonical form `has_nulls` / equality / the exports rely on).
    #[cfg(debug_assertions)]
    pub(crate) fn debug_check(&self, len: usize, column: &str) {
        assert!(self.covers(len), "validity of {column:?} covers the wrong length");
        if let Some(bm) = self.packed() {
            assert_eq!(bm.len(), len, "validity of {column:?} covers the wrong length");
            assert!(bm.null_count() > 0 || bm.keep_capacity, "validity of {column:?} is a bitmap without a hole");
        }
    }

    /// Combined validity of two equal-length columns: present only where **both**
    /// are present — the missing-value rule for a binary op (`x ∘ NA = NA`).
    #[doc(hidden)]
    pub fn and(&self, other: &Validity) -> Result<Validity> {
        if let (Some(a), Some(b)) = (self.covered_len(), other.covered_len()) {
            if a != b {
                return Err(VolasError::Shape(format!(
                    "validity length mismatch: {a} vs {b}"
                )));
            }
        }
        if !self.has_nulls() { return Ok(other.clone()); }
        if !other.has_nulls() { return Ok(self.clone()); }
        if let (ValidityStorage::Prefix(a), ValidityStorage::Prefix(b)) = (&self.0, &other.0) {
            return Ok(Self::missing_prefix(a.len, a.missing.max(b.missing)));
        }
        let len = self.covered_len().expect("mask with holes has an extent");
        Validity::from_valid_iter(len, (0..len).map(|i| self.is_valid_in_bounds(i) && other.is_valid(i)))
    }
}

impl PartialEq for Validity {
    /// Dense compares equal to an all-present bitmap (the constructors keep
    /// `Some` non-trivial, so in practice this reduces to comparing patterns).
    fn eq(&self, other: &Self) -> bool {
        match (self.bitmap(), other.bitmap()) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                if a.len() != b.len() || a.null_count() != b.null_count() { return false; }
                match (&self.0, &other.0) {
                    (ValidityStorage::Packed(a), ValidityStorage::Packed(b)) => a == b,
                    (ValidityStorage::Prefix(_), ValidityStorage::Prefix(_)) => true,
                    _ => (0..a.len()).all(|row| a.get(row) == b.get(row)),
                }
            }
            // Constructors collapse all-present to `None`, so a `Some` here has a
            // missing value and can never equal a dense `None`.
            (Some(_), None) | (None, Some(_)) => false,
        }
    }
}

#[cfg(test)]
#[path = "validity/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "validity/tests_views.rs"]
mod tests_views;

#[cfg(test)]
#[path = "validity/growth_spare_tests.rs"]
mod growth_spare_tests;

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
