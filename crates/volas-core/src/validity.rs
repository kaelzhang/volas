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

use std::sync::{OnceLock, atomic::{AtomicU64, Ordering}};
use crate::buffer::{try_alloc_host_vec, Buffer};
use crate::error::{Result, VolasError};
use crate::materialization::{AdmittedArc, AdmittedWorkspace};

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
#[derive(Debug)]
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

impl Clone for Bitmap {
    fn clone(&self) -> Self {
        Self {
            full: self.full.clone(), last: self.last, len: self.len, nulls: self.nulls,
            fact_version: self.fact_version.clone(), prepared: self.prepared, keep_capacity: self.keep_capacity,
        }
    }
}

/// Words needed to hold `len` bits.
pub(crate) const fn words_for(len: usize) -> usize {
    len.div_ceil(64)
}

impl Bitmap {
    pub(crate) const SHARED_BYTES: usize = AdmittedArc::<Self>::allocation_bytes() as usize;

    pub(super) fn into_admitted_arc(
        full: Buffer<u64>, last: u64, len: usize, nulls: usize,
        prepared: bool, keep_capacity: bool, workspace: &AdmittedWorkspace,
    ) -> Result<AdmittedArc<Bitmap>> {
        let bitmap = Bitmap { full, last, len, nulls, fact_version: OnceLock::new(), prepared, keep_capacity };
        AdmittedArc::try_new(bitmap, &workspace.with_role("validity owner"))
    }

    pub(super) fn build_funded_arc(
        mut flags: impl ExactSizeIterator<Item = bool>, nulls: usize,
        capacity: usize, prepared: bool, workspace: &AdmittedWorkspace,
    ) -> Result<AdmittedArc<Bitmap>> {
        let len = flags.len();
        let words_ws = workspace.with_role("validity words");
        let mut words = words_ws.vec(capacity)?;
        for _ in 0..words_for(len) {
            let word = flags.by_ref().take(64).enumerate().fold(0u64, |w, (b, v)| w | (u64::from(v) << b));
            words.try_push(word, &words_ws)?;
        }
        let full = Buffer::from_admitted(words, &words_ws)?;
        Self::into_admitted_arc(full, 0, len, nulls, prepared, false, workspace)
    }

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
    fn growth_range(&self, total: usize, replacement: Option<bool>) -> Option<(usize, usize)> {
        let prefix = if self.len.is_multiple_of(64) {
            self.full.len()
        } else {
            self.len / 64
        };
        let target = words_for(total).saturating_sub(1);
        let append = (target > prefix).then_some(prefix);
        let edit = replacement.and_then(|valid| {
            let row = self.len.checked_sub(1)?;
            let word = row / 64;
            (word < self.full.len() && self.get_in_bounds(row) != valid).then_some(word)
        });
        let from = match (append, edit) {
            (Some(append), Some(edit)) => append.min(edit),
            (Some(from), None) | (None, Some(from)) => from,
            (None, None) => return None,
        };
        Some((from, target.saturating_sub(self.full.len())))
    }

    /// An all-present mask of `len` bits (every value valid), admitted against
    /// host physical memory before allocating.
    pub fn all_valid(len: usize) -> Result<Bitmap> {
        let mut words = try_alloc_host_vec::<u64>(words_for(len), "validity words")?;
        fill_present(&mut words, len);
        Ok(Bitmap::from_words(words, len, 0))
    }

    /// Use the first `len` flags (true = present) and treat omitted flags as
    /// missing. Bitmap storage is admitted against host physical memory.
    pub fn from_valid_iter(len: usize, valid: impl IntoIterator<Item = bool>) -> Result<Bitmap> {
        let count = words_for(len);
        let mut words = try_alloc_host_vec::<u64>(count, "validity words")?;
        words.resize(count, 0);
        Ok(Bitmap::filled(words, len, valid))
    }

    /// The mask of `len` bits set from `valid` in `words`, the zeroed words covering it.
    fn filled(words: Vec<u64>, len: usize, valid: impl IntoIterator<Item = bool>) -> Bitmap {
        let mut builder = ValidityBuilder::new(words, len);
        builder.extend(valid);
        builder.into_bitmap()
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
    debug_assert!(words.is_empty());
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

#[derive(Debug, Default)]
enum ValidityStorage {
    #[default]
    Dense,
    Packed(AdmittedArc<Bitmap>),
    Prefix(MissingPrefix),
}

pub use selection::BitmapView;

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

enum ValidityFunding<'a> {
    Workspace(&'a AdmittedWorkspace),
    Batch(&'a mut crate::materialization::AdmittedBatch),
}

enum AdmittedValidityState {
    Dense,
    Prefix { missing: usize, seen_valid: bool },
    Packed(crate::materialization::AdmittedVec<u64>),
}

/// Budget-admitted validity mask builder with lazy `Dense` / `Prefix` / `Packed` storage.
pub struct AdmittedValidityBuilder<'a> {
    len: usize,
    written: usize,
    state: AdmittedValidityState,
    funding: ValidityFunding<'a>,
}

impl<'a> AdmittedValidityBuilder<'a> {
    /// Create a lazy validity builder funded from `ws`.
    pub fn new(len: usize, ws: &'a AdmittedWorkspace) -> Result<Self> {
        Ok(Self { len, written: 0, state: AdmittedValidityState::Dense, funding: ValidityFunding::Workspace(ws) })
    }

    pub(crate) fn from_batch(len: usize, batch: &'a mut crate::materialization::AdmittedBatch) -> Result<Self> {
        Ok(Self { len, written: 0, state: AdmittedValidityState::Dense, funding: ValidityFunding::Batch(batch) })
    }

    fn alloc_packed(&mut self, valid_start: usize, valid_end: usize) -> Result<()> {
        let count = words_for(self.len);
        let mut words = match &mut self.funding {
            ValidityFunding::Workspace(ws) => ws.with_role("validity words").vec::<u64>(count)?,
            ValidityFunding::Batch(batch) => batch.take_vec::<u64>(count, "validity words")?,
        };
        words.resize_within_capacity(count, 0);
        set_bit_range(words.as_mut_slice(), valid_start, valid_end);
        self.state = AdmittedValidityState::Packed(words);
        Ok(())
    }

    /// Push one validity flag (`true` = present, `false` = missing).
    pub fn push(&mut self, valid: bool) -> Result<()> {
        if self.written >= self.len { return Ok(()); }
        let i = self.written;
        match &mut self.state {
            AdmittedValidityState::Dense if !valid => {
                if i == 0 {
                    self.state = AdmittedValidityState::Prefix { missing: 1, seen_valid: false };
                } else {
                    self.alloc_packed(0, i)?;
                }
            }
            AdmittedValidityState::Dense => {}
            AdmittedValidityState::Prefix { missing, seen_valid } => {
                if valid {
                    *seen_valid = true;
                } else if !*seen_valid {
                    *missing += 1;
                } else {
                    let start = *missing;
                    self.alloc_packed(start, i)?;
                }
            }
            AdmittedValidityState::Packed(words) => {
                if valid { words.as_mut_slice()[i / 64] |= 1u64 << (i % 64); }
            }
        }
        self.written = i + 1;
        Ok(())
    }

    /// Extend the builder from an iterator of validity flags up to `len`.
    pub fn extend(&mut self, iter: impl IntoIterator<Item = bool>) -> Result<()> {
        for valid in iter {
            if self.written >= self.len { break; }
            self.push(valid)?;
        }
        Ok(())
    }

    /// Finish the mask. Any unwritten trailing entries are treated as missing.
    pub fn finish(mut self) -> Result<Validity> {
        if self.written < self.len {
            match self.state {
                AdmittedValidityState::Dense if self.written == 0 => return Ok(Validity::missing_prefix(self.len, self.len)),
                AdmittedValidityState::Dense => { let end = self.written; self.alloc_packed(0, end)?; }
                AdmittedValidityState::Prefix { seen_valid: false, .. } => return Ok(Validity::missing_prefix(self.len, self.len)),
                AdmittedValidityState::Prefix { missing, seen_valid: true } => { let end = self.written; self.alloc_packed(missing, end)?; }
                AdmittedValidityState::Packed(_) => {}
            }
        }
        match self.state {
            AdmittedValidityState::Dense => Ok(Validity::dense()),
            AdmittedValidityState::Prefix { missing, .. } => Ok(Validity::missing_prefix(self.len, missing)),
            AdmittedValidityState::Packed(mut words) => match self.funding {
                ValidityFunding::Workspace(ws) => Validity::from_admitted_words(words, self.len, ws),
                ValidityFunding::Batch(batch) => {
                    if !self.len.is_multiple_of(64) {
                        if let Some(last) = words.as_mut_slice().last_mut() { *last &= (1u64 << (self.len % 64)) - 1; }
                    }
                    let nulls = self.len - present_bits(words.as_slice());
                    if nulls == 0 { return Ok(Validity::dense()); }
                    if nulls == self.len { return Ok(Validity::missing_prefix(self.len, nulls)); }
                    let full = batch.take_buffer(words)?;
                    let bitmap = batch.take_arc(
                        Bitmap { full, last: 0, len: self.len, nulls, fact_version: OnceLock::new(), prepared: false, keep_capacity: false },
                        "validity owner",
                    )?;
                    Ok(Validity(ValidityStorage::Packed(bitmap)))
                }
            },
        }
    }
}

fn set_bit_range(words: &mut [u64], start: usize, end: usize) {
    if start >= end { return; }
    let (first, last) = (start / 64, (end - 1) / 64);
    let start_mask = u64::MAX << (start % 64);
    let end_mask = if end.is_multiple_of(64) { u64::MAX } else { (1u64 << (end % 64)) - 1 };
    if first == last {
        words[first] |= start_mask & end_mask;
    } else {
        words[first] |= start_mask;
        words[first + 1..last].fill(u64::MAX);
        words[last] |= end_mask;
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
                Self(ValidityStorage::Packed(bitmap.clone()))
            }
            ValidityStorage::Prefix(prefix) => Self(ValidityStorage::Prefix(*prefix)),
            _ => Self::dense(),
        }
    }
}

fn make_mut_untracked(arc: &mut AdmittedArc<Bitmap>) -> &mut Bitmap {
    if AdmittedArc::get_mut(arc).is_none() {
        *arc = AdmittedArc::new_untracked((**arc).clone(), "validity owner");
    }
    AdmittedArc::get_mut(arc).expect("sole AdmittedArc<Bitmap>")
}

impl Validity {
    /// Exact byte cost of the shared owner control blocks for a materialized validity bitmap.
    pub const OWNER_BYTES: usize = Buffer::<u64>::VEC_OWNER_BYTES + Bitmap::SHARED_BYTES;

    pub(crate) fn admit_storage_in(&self, scope: &mut crate::BudgetScope<'_>) -> Result<()> {
        if let Some(bitmap) = self.packed() {
            bitmap.owner().admit_in(scope)?;
            bitmap.full.admit_storage_in(scope)?;
        }
        Ok(())
    }

    pub(crate) fn from_record_flags(flags: &[u8], scope: &mut crate::BudgetScope<'_>) -> Result<Self> {
        Self::from_flags_in(flags.iter().map(|&flag| flag != 0), false, scope)
    }

    pub(crate) fn from_flags_in(
        flags: impl ExactSizeIterator<Item = bool> + Clone, prepared: bool, scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Self> {
        let workspace = scope.workspace("validity words");
        Self::from_flags_workspace_with(flags, prepared, &workspace)
    }

    fn packed(&self) -> Option<&AdmittedArc<Bitmap>> {
        match &self.0 { ValidityStorage::Packed(bitmap) => Some(bitmap), _ => None }
    }

    fn packed_mut(&mut self) -> Option<&mut AdmittedArc<Bitmap>> {
        match &mut self.0 { ValidityStorage::Packed(bitmap) => Some(bitmap), _ => None }
    }

    #[cfg(test)]
    pub(crate) fn all_missing(len: usize) -> Result<Self> {
        let mut budget = crate::MemoryBudget::host_default();
        let scope = budget.scope();
        let workspace = scope.workspace("validity words");
        let count = words_for(len);
        let mut words = workspace.vec(count)?;
        for _ in 0..count {
            words.try_push(0, &workspace)?;
        }
        let out = Self::from_admitted_words(words, len, &workspace)?;
        scope.commit();
        Ok(out)
    }

    #[doc(hidden)]
    pub fn missing_prefix(len: usize, missing: usize) -> Self {
        let missing = missing.min(len);
        if missing == 0 { return Self::dense(); }
        Self(ValidityStorage::Prefix(MissingPrefix { len, missing }))
    }

    pub(crate) fn has_inline_missing_prefix(&self) -> bool {
        matches!(self.0, ValidityStorage::Prefix(_))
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
        if bm.null_count() == 0 { Self::dense() } else { Self(ValidityStorage::Packed(AdmittedArc::new_untracked(bm, "validity owner"))) }
    }

    /// Use the first `len` validity flags and treat omitted flags as missing.
    /// The mask stays dense when all are present. Nothing is allocated until the first missing
    /// flag: a mask without a hole never exists, so a result with no missing value
    /// holds no bitmap at any point. The words are admitted against host physical
    /// memory before allocating.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Memory`] if bitmap storage exceeds the host memory
    /// budget or allocation fails.
    pub fn from_valid_iter(len: usize, valid: impl IntoIterator<Item = bool>) -> Result<Validity> {
        let mut valid = valid.into_iter();
        let (mut present, mut exhausted) = (0, false);
        while present < len {
            match valid.next() {
                Some(true) => present += 1,
                Some(false) => break,
                None => { exhausted = true; break; }
            }
        }
        if present == len { return Ok(Validity::dense()); }
        let count = words_for(len);
        let mut words = try_alloc_host_vec::<u64>(count, "validity words")?;
        words.resize(count, 0);
        words[..present / 64].fill(u64::MAX);
        if !present.is_multiple_of(64) { words[present / 64] = (1u64 << (present % 64)) - 1; }
        let mut builder = ValidityBuilder { words, len, written: present + 1 };
        if !exhausted { builder.extend(valid); }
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

    /// Whether cell `i` can be updated to `valid` in place without allocating.
    #[inline]
    pub(crate) fn can_set_in_place(&self, i: usize, valid: bool) -> bool {
        match &self.0 {
            ValidityStorage::Dense => valid,
            ValidityStorage::Packed(arc) => {
                arc.get_in_bounds(i) == valid || AdmittedArc::strong_count(arc) == 1
            }
            ValidityStorage::Prefix(prefix) => (i >= prefix.missing) == valid,
        }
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
                if arc.get_in_bounds(i) == valid {
                    return;
                }
                // Filling the last hole empties the mask, so it re-collapses to
                // dense — preserving the "Some ⇒ has a missing value" invariant that
                // `has_nulls` / `null_count` / `PartialEq` / the NA-aware export paths
                // rely on. The bitmap keeps its missing count, so this is O(1).
                let bm = make_mut_untracked(arc);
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
        self.0 = ValidityStorage::Packed(AdmittedArc::new_untracked(bm, "validity owner"));
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn materialize_missing_in_bounds(&mut self, i: usize, len: usize) {
        self.materialize_missing(i, len).expect("column length fits validity bitmap");
    }

    pub(crate) fn growth_needs_staging(&self, len: usize, added: usize, missing: bool, replacement: Option<bool>) -> Result<bool> {
        if let Some(bits) = self.packed() {
            let total = len.checked_add(added)
                .ok_or_else(|| crate::materialization::capacity_overflow("validity words"))?;
            return Ok(AdmittedArc::strong_count(bits) != 1 || bits.growth_range(total, replacement)
                .is_some_and(|(from, spare)| !bits.full.is_reserved_from(from, spare)));
        }
        Ok(self.growth_bytes_for_edit(len, added, missing, replacement)? != 0)
    }

    pub(crate) fn mark_growth_prepared(&mut self) {
        if let Some(bits) = self.packed_mut().and_then(AdmittedArc::get_mut) {
            bits.prepared = true;
        }
    }

    /// Bytes [`prepare_growth`](Self::prepare_growth) will require for its full-word
    /// storage (`0` when no bitmap allocation or growth is needed).
    pub(crate) fn growth_bytes_for_edit(
        &self, len: usize, added: usize, missing: bool, replacement: Option<bool>,
    ) -> Result<u128> {
        if self.is_unmasked_storage() && !missing {
            return Ok(0);
        }
        let total = len.checked_add(added)
            .ok_or_else(|| crate::materialization::capacity_overflow("validity words"))?;
        let full = words_for(total).saturating_sub(1);
        if let Some(arc) = self.packed() {
            let Some((from, add)) = arc.growth_range(total, replacement) else { return Ok(0); };
            if AdmittedArc::strong_count(arc) > 1 {
                // Cloning `arc` will clone `arc.full`, so the allocation will no longer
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

    /// Bytes [`stage_scatter_funded`](Self::stage_scatter_funded) will require
    /// on a clone of `self` (where any packed `AdmittedArc<Bitmap>` is guaranteed shared).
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
            if cloned || AdmittedArc::strong_count(arc) > 1 {
                return arc.full.growth_bytes_after_clone(word, 0)
                    .map(|bytes| bytes + arc.tail_bytes());
            }
            return arc.full.growth_bytes(word, 0);
        }
        Ok(self.new_bitmap_bytes(words_for(len)))
    }

    fn new_bitmap_bytes(&self, words: usize) -> u128 {
        let owners = if self.has_inline_missing_prefix() { Self::OWNER_BYTES } else { 0 };
        words as u128 * size_of::<u64>() as u128 + owners as u128
    }

    /// Fallibly make bits from `from` on exclusively writable without publishing
    /// a 0-null bitmap on `self`: when `self` is already masked its full words
    /// are made exclusive in place; when dense and `missing` is true, returns a
    /// staged `AdmittedArc<Bitmap>` ready to install in O(1) at commit.
    pub(crate) fn stage_scatter(&mut self, len: usize, from: usize, missing: bool) -> Result<Option<AdmittedArc<Bitmap>>> {
        if self.is_unmasked_storage() && !missing {
            return Ok(None);
        }
        if let Some(arc) = self.packed_mut() {
            let word = (from / 64).min(arc.full.len());
            let bitmap = make_mut_untracked(arc);
            bitmap.full.try_reserve_from(word, 0)?;
            return Ok(None);
        }
        let count = words_for(len);
        let mut words = try_alloc_host_vec::<u64>(count, "validity words")?;
        let mut flags = (0..len).map(|row| self.is_valid_in_bounds(row));
        for _ in 0..count {
            let word = flags.by_ref().take(64).enumerate().fold(0u64, |word, (bit, valid)| {
                word | (u64::from(valid) << bit)
            });
            words.push(word);
        }
        let mut bm = Bitmap::from_words(words, len, self.null_count());
        bm.prepared = true;
        Ok(Some(AdmittedArc::new_untracked(bm, "validity owner")))
    }

    /// Install a bitmap staged by [`stage_scatter`](Self::stage_scatter) or mark
    /// an already-exclusive bitmap prepared for a multi-write commit without allocating.
    pub(crate) fn install_staged(&mut self, staged: Option<AdmittedArc<Bitmap>>) {
        if let Some(arc) = staged {
            self.0 = ValidityStorage::Packed(arc);
        } else if let Some(bm) = self.packed_mut().and_then(AdmittedArc::get_mut) {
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
        let mut budget = crate::MemoryBudget::host_default();
        let mut scope = budget.scope();
        self.prepare_growth_funded(len, added, missing, None, &mut scope)?;
        scope.commit();
        Ok(())
    }

    pub(crate) fn prepare_growth_funded(
        &mut self, len: usize, added: usize, missing: bool, replacement: Option<bool>,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<()> {
        if self.is_unmasked_storage() && !missing {
            return Ok(());
        }
        let total = len.checked_add(added)
            .ok_or_else(|| crate::materialization::capacity_overflow("validity words"))?;
        if let Some(arc) = self.packed_mut() {
            let bitmap = AdmittedArc::try_make_mut(arc, &scope.workspace("validity owner"))?;
            if let Some((from, add)) = bitmap.growth_range(total, replacement) {
                bitmap.full.try_reserve_from_funded(from, add, scope)?;
            }
            bitmap.prepared = true;
        } else {
            let target = crate::materialization::growth_capacity(words_for(len), words_for(total));
            let nulls = self.null_count();
            let workspace = scope.workspace("validity words");
            let mut bitmap = Bitmap::build_funded_arc(
                (0..len).map(|row| self.is_valid_in_bounds(row)), nulls, target, true, &workspace,
            )?;
            AdmittedArc::get_mut(&mut bitmap).expect("new bitmap").split_tail();
            self.0 = ValidityStorage::Packed(bitmap);
        }
        Ok(())
    }

    pub(crate) fn finish_growth(&mut self) {
        if let Some(b) = self.packed_mut().and_then(AdmittedArc::get_mut) { b.prepared = false; }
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
            self.0 = ValidityStorage::Packed(AdmittedArc::new_untracked(bitmap, "validity owner"));
        } else if self.has_inline_missing_prefix() {
            self.prepare_scatter(len, len, false).expect("admitted column length");
        }
        let arc = self.packed_mut().expect("bitmap prepared for append");
        debug_assert_eq!(arc.len(), len, "the mask covers the column");
        make_mut_untracked(arc)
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
