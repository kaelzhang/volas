//! Typed allocation layouts (`AllocLayout`), composable peak/retained plans
//! (`AllocPlan`), pre-funded execution (`FundedPlan`), and scoped scratch
//! reclamation (`ScratchGuard`) (`M17`, `V-05`, `V-06`).
//!
//! Every allocation layout value both prices (`exact_bytes`) and performs
//! (`allocate`) its own allocation so pricing and execution cannot drift.

use std::fmt;
use std::hash::{BuildHasher, Hash};
use std::marker::PhantomData;

use crate::{Buffer, Element, Result, SeededHashBuilder, StrBuffer, Validity};

use super::alloc::{AllocSink, ReservedCredit};
use super::arc::{AdmittedArc, ArcSlot};
use super::budget::CapSource;
use super::containers::{
    deque_upper_capacity, AdmittedDeque, AdmittedHashMap, AdmittedHashSet, AdmittedString,
};
use super::ownership::{checked_vec_bytes, Debit, WIDE_SPILL_EXACT_BYTES};
use super::state::{Capacity, StateShare};
use super::{capacity_overflow, AdmittedVec, MemoryReservation};

/// Exact SwissTable control-group width for `hashbrown 0.15.5` on the current target:
/// 16 bytes on x86/x86_64 with SSE2, and `size_of::<usize>()` (8 on 64-bit including
/// aarch64 NEON `uint8x8_t`, 4 on 32-bit) on all other targets.
#[cfg(all(
    target_feature = "sse2",
    any(target_arch = "x86", target_arch = "x86_64"),
    not(miri),
))]
const HASH_GROUP_WIDTH: u128 = 16;

#[cfg(not(all(
    target_feature = "sse2",
    any(target_arch = "x86", target_arch = "x86_64"),
    not(miri),
)))]
const HASH_GROUP_WIDTH: u128 = std::mem::size_of::<usize>() as u128;

/// Exact bucket count `hashbrown 0.15.5` allocates for `entries` elements.
#[inline]
const fn hashbrown_buckets(entries: usize) -> u128 {
    if entries == 0 {
        return 0;
    }
    if entries < 8 {
        return if entries < 4 { 4 } else { 8 };
    }
    ((entries as u128) * 8 / 7).next_power_of_two()
}

/// Exact byte footprint of a `hashbrown 0.15.5` table holding `entries` slots of
/// `slot_bytes` bytes with `slot_align`-byte alignment.
fn checked_hashbrown_table_bytes(
    entries: usize,
    slot_bytes: usize,
    slot_align: usize,
    role: &'static str,
) -> Result<u128> {
    if entries == 0 {
        return Ok(0);
    }
    if entries > isize::MAX as usize {
        return Err(capacity_overflow(role));
    }
    let min_cap = match (HASH_GROUP_WIDTH, slot_bytes) {
        (16, 0..=1) => 14,
        (16, 2..=3) | (8, 0..=1) => 7,
        _ => 3,
    };
    let effective = if entries < min_cap { min_cap } else { entries };
    let buckets = hashbrown_buckets(effective);
    let ctrl_align = if (slot_align as u128) > HASH_GROUP_WIDTH {
        slot_align as u128
    } else {
        HASH_GROUP_WIDTH
    };
    let data_bytes = buckets
        .checked_mul(slot_bytes as u128)
        .ok_or_else(|| capacity_overflow(role))?;
    let ctrl_offset = data_bytes
        .div_ceil(ctrl_align)
        .checked_mul(ctrl_align)
        .ok_or_else(|| capacity_overflow(role))?;
    let total = ctrl_offset
        .checked_add(buckets)
        .and_then(|v| v.checked_add(HASH_GROUP_WIDTH))
        .ok_or_else(|| capacity_overflow(role))?;
    if total > isize::MAX as u128 {
        return Err(capacity_overflow(role));
    }
    Ok(total)
}

/// Single owner of both cost (`exact_bytes`) and allocation (`allocate`) for a
/// typed storage primitive (`M17`).
pub trait AllocLayout: Sized {
    type Output;
    fn exact_bytes(&self) -> Result<u128>;
    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output>;
}

/// Exact layout for an [`AdmittedVec<T>`] of capacity `cap`.
pub struct VecLayout<T> {
    cap: usize,
    _t: PhantomData<T>,
}

impl<T> Clone for VecLayout<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for VecLayout<T> {}
impl<T> fmt::Debug for VecLayout<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VecLayout").field("cap", &self.cap).finish()
    }
}

impl<T> VecLayout<T> {
    #[inline]
    pub const fn new(cap: usize) -> Self {
        Self {
            cap,
            _t: PhantomData,
        }
    }

    #[inline]
    pub const fn cap(&self) -> usize {
        self.cap
    }
}

impl<T> AllocLayout for VecLayout<T> {
    type Output = AdmittedVec<T>;

    #[inline]
    fn exact_bytes(&self) -> Result<u128> {
        checked_vec_bytes::<T>(self.cap, "vector")
    }

    #[inline]
    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        sink.vec::<T>(self.cap)
    }
}

/// Exact layout for an [`AdmittedString`] of byte capacity `cap`.
#[derive(Clone, Copy, Debug)]
pub struct StringLayout {
    cap: usize,
}

impl StringLayout {
    #[inline]
    pub const fn new(cap: usize) -> Self {
        Self { cap }
    }

    #[inline]
    pub const fn cap(&self) -> usize {
        self.cap
    }
}

impl AllocLayout for StringLayout {
    type Output = AdmittedString;

    #[inline]
    fn exact_bytes(&self) -> Result<u128> {
        if self.cap > isize::MAX as usize {
            return Err(capacity_overflow("string"));
        }
        Ok(self.cap as u128)
    }

    #[inline]
    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        sink.string(self.cap)
    }
}

/// Exact layout for an [`AdmittedDeque<T>`] of capacity `cap`.
pub struct DequeLayout<T> {
    cap: usize,
    _t: PhantomData<T>,
}

impl<T> Clone for DequeLayout<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for DequeLayout<T> {}
impl<T> fmt::Debug for DequeLayout<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DequeLayout")
            .field("cap", &self.cap)
            .finish()
    }
}

impl<T> DequeLayout<T> {
    #[inline]
    pub const fn new(cap: usize) -> Self {
        Self {
            cap,
            _t: PhantomData,
        }
    }

    #[inline]
    pub const fn cap(&self) -> usize {
        self.cap
    }
}

impl<T> AllocLayout for DequeLayout<T> {
    type Output = AdmittedDeque<T>;

    #[inline]
    fn exact_bytes(&self) -> Result<u128> {
        let upper_cap = deque_upper_capacity::<T>(self.cap, "deque")?;
        checked_vec_bytes::<T>(upper_cap, "deque")
    }

    #[inline]
    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        sink.deque::<T>(self.cap)
    }
}

#[derive(Debug)]
struct HeaderDebit {
    debit: Debit,
    capacity: StateShare<Capacity>,
    cap_source: CapSource,
    bytes: u128,
    scratch: bool,
}

impl HeaderDebit {
    fn carve(sink: &mut AllocSink<'_, '_>, bytes: u128) -> Result<Self> {
        let debit = sink.carve_debit(1, bytes)?;
        let capacity = sink.capacity_share().clone();
        let cap_source = sink.cap_source();
        let scratch = sink.funded_credit().is_some_and(|(_, s)| s);
        Ok(Self {
            debit,
            capacity,
            cap_source,
            bytes,
            scratch,
        })
    }

    fn spend<R>(self, role: &'static str, f: impl FnOnce(&mut AllocSink<'_, '_>) -> R) -> R {
        let credit = ReservedCredit::new(self.debit, self.bytes);
        let mut sink = AllocSink::funded(&credit, &self.capacity, self.cap_source, role, self.scratch);
        let out = f(&mut sink);
        drop(sink);
        credit.refund_on_drop();
        out
    }
}

/// Pre-funded builder for a [`Buffer<T>`] returned by [`BufferLayout<T>`].
///
/// Holds both the exact-capacity backing vector and the pre-carved shared
/// header debit so [`Self::finish`] publishes the buffer without touching the
/// ledger again.
#[derive(Debug)]
pub struct AdmittedBufferBuilder<T: Element> {
    values: AdmittedVec<T>,
    header: Option<HeaderDebit>,
}

impl<T: Element> AdmittedBufferBuilder<T> {
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.values.capacity()
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self.values.as_slice()
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.values.as_mut_slice()
    }

    #[inline]
    pub fn push(&mut self, value: T) {
        assert!(
            self.values.len() < self.values.capacity(),
            "AdmittedBufferBuilder::push exceeded pre-allocated capacity {}",
            self.values.capacity()
        );
        self.values.push_reserved(value);
    }

    #[inline]
    pub fn extend_from_slice(&mut self, slice: &[T]) {
        assert!(
            self.values.len() + slice.len() <= self.values.capacity(),
            "AdmittedBufferBuilder::extend_from_slice exceeded pre-allocated capacity {}",
            self.values.capacity()
        );
        for &v in slice {
            self.values.push_reserved(v);
        }
    }

    #[inline]
    pub fn resize(&mut self, len: usize, value: T) {
        assert!(
            len <= self.values.capacity(),
            "AdmittedBufferBuilder::resize exceeded pre-allocated capacity {}",
            self.values.capacity()
        );
        self.values.resize_within_capacity(len, value);
    }

    /// Consume the builder and return its underlying vector, refunding the
    /// unused buffer-owner header debit.
    #[inline]
    pub fn into_admitted_vec(self) -> AdmittedVec<T> {
        drop(self.header);
        self.values
    }

    /// Publish the filled storage as an immutable [`Buffer<T>`].
    pub fn finish(self) -> Result<Buffer<T>> {
        let Some(header) = self.header else {
            return Ok(Buffer::empty());
        };
        let values = self.values;
        header.spend("buffer owner", |sink| Buffer::from_admitted(values, sink))
    }

    #[allow(dead_code)]
    pub(crate) fn finish_no_nan(self) -> Result<Buffer<T>> {
        let Some(header) = self.header else {
            return Ok(Buffer::empty());
        };
        let values = self.values;
        header.spend("buffer owner", |sink| Buffer::from_admitted_no_nan(values, sink))
    }
}

/// Exact layout for a [`Buffer<T>`] of length `len` (payload + owner header).
pub struct BufferLayout<T: Element> {
    len: usize,
    _t: PhantomData<T>,
}

impl<T: Element> Clone for BufferLayout<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: Element> Copy for BufferLayout<T> {}
impl<T: Element> fmt::Debug for BufferLayout<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BufferLayout")
            .field("len", &self.len)
            .finish()
    }
}

impl<T: Element> BufferLayout<T> {
    #[inline]
    pub const fn new(len: usize) -> Self {
        Self {
            len,
            _t: PhantomData,
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T: Element> AllocLayout for BufferLayout<T> {
    type Output = AdmittedBufferBuilder<T>;

    #[inline]
    fn exact_bytes(&self) -> Result<u128> {
        if self.len == 0 {
            return Ok(0);
        }
        checked_vec_bytes::<T>(self.len, "buffer values")?
            .checked_add(Buffer::<T>::VEC_OWNER_BYTES as u128)
            .ok_or_else(|| capacity_overflow("buffer"))
    }

    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        if self.len == 0 {
            return Ok(AdmittedBufferBuilder {
                values: AdmittedVec::empty(),
                header: None,
            });
        }
        let header = HeaderDebit::carve(
            &mut sink.with_role("buffer owner"),
            Buffer::<T>::VEC_OWNER_BYTES as u128,
        )?;
        let values = sink.with_role("buffer values").vec::<T>(self.len)?;
        Ok(AdmittedBufferBuilder {
            values,
            header: Some(header),
        })
    }
}

/// Pre-funded builder for a materialized [`Validity`] mask returned by
/// [`ValidityLayout`].
#[derive(Debug)]
pub struct AdmittedValidityBuilder {
    words: AdmittedVec<u64>,
    len: usize,
    written: usize,
    header: Option<HeaderDebit>,
}

impl AdmittedValidityBuilder {
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn words_mut(&mut self) -> &mut [u64] {
        self.words.as_mut_slice()
    }

    #[inline]
    pub fn set(&mut self, index: usize, valid: bool) {
        assert!(index < self.len, "validity index {index} out of bounds for len {}", self.len);
        let word = &mut self.words.as_mut_slice()[index / 64];
        let mask = 1u64 << (index % 64);
        if valid {
            *word |= mask;
        } else {
            *word &= !mask;
        }
    }

    #[inline]
    pub fn push(&mut self, valid: bool) {
        if self.written >= self.len {
            return;
        }
        if valid {
            let i = self.written;
            self.words.as_mut_slice()[i / 64] |= 1u64 << (i % 64);
        }
        self.written += 1;
    }

    #[inline]
    pub fn extend(&mut self, iter: impl IntoIterator<Item = bool>) {
        for valid in iter {
            if self.written >= self.len {
                break;
            }
            self.push(valid);
        }
    }

    /// Finish the mask. All-valid or all-missing masks drop their backing words
    /// and refund their debits automatically.
    pub fn finish(self) -> Result<Validity> {
        let Some(header) = self.header else {
            return Ok(Validity::dense());
        };
        let words = self.words;
        let len = self.len;
        header.spend("validity owner", |sink| {
            Validity::from_admitted_words(words, len, sink)
        })
    }
}

/// Exact layout for a materialized [`Validity`] bitmap covering `len` rows.
#[derive(Clone, Copy, Debug)]
pub struct ValidityLayout {
    len: usize,
}

impl ValidityLayout {
    #[inline]
    pub const fn new(len: usize) -> Self {
        Self { len }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl AllocLayout for ValidityLayout {
    type Output = AdmittedValidityBuilder;

    #[inline]
    fn exact_bytes(&self) -> Result<u128> {
        if self.len == 0 {
            return Ok(0);
        }
        checked_vec_bytes::<u64>(self.len.div_ceil(64), "validity words")?
            .checked_add(Validity::OWNER_BYTES as u128)
            .ok_or_else(|| capacity_overflow("validity"))
    }

    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        if self.len == 0 {
            return Ok(AdmittedValidityBuilder {
                words: AdmittedVec::empty(),
                len: 0,
                written: 0,
                header: None,
            });
        }
        let header = HeaderDebit::carve(
            &mut sink.with_role("validity owner"),
            Validity::OWNER_BYTES as u128,
        )?;
        let word_count = self.len.div_ceil(64);
        let mut words = sink.with_role("validity words").vec::<u64>(word_count)?;
        words.resize_within_capacity(word_count, 0);
        Ok(AdmittedValidityBuilder {
            words,
            len: self.len,
            written: 0,
            header: Some(header),
        })
    }
}

/// Pre-funded builder for a [`StrBuffer`] returned by [`Utf8BufferLayout`].
#[derive(Debug)]
pub struct AdmittedUtf8Builder {
    offsets: AdmittedVec<i64>,
    data: AdmittedVec<u8>,
    rows: usize,
    headers: HeaderDebit,
}

impl AdmittedUtf8Builder {
    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn push(&mut self, s: &str) -> Result<()> {
        assert!(
            self.len() < self.rows,
            "AdmittedUtf8Builder::push exceeded planned rows {}",
            self.rows
        );
        let bytes = s.as_bytes();
        assert!(
            self.data.len() + bytes.len() <= self.data.capacity(),
            "AdmittedUtf8Builder::push exceeded planned payload capacity {}",
            self.data.capacity()
        );
        for &b in bytes {
            self.data.push_reserved(b);
        }
        let offset = i64::try_from(self.data.len())
            .map_err(|_| capacity_overflow("string offsets"))?;
        self.offsets.push_reserved(offset);
        Ok(())
    }

    #[inline]
    pub fn push_empty(&mut self) -> Result<()> {
        self.push("")
    }

    /// Publish the filled offsets and payload bytes as a [`StrBuffer`].
    pub fn finish(self) -> Result<StrBuffer> {
        let offsets = self.offsets;
        let data = self.data;
        self.headers.spend("buffer owner", |sink| {
            StrBuffer::from_admitted_parts_in(offsets, data, sink)
        })
    }
}

/// Exact layout for a [`StrBuffer`] with `rows` rows and `payload_bytes` UTF-8 bytes.
#[derive(Clone, Copy, Debug)]
pub struct Utf8BufferLayout {
    rows: usize,
    payload_bytes: usize,
}

impl Utf8BufferLayout {
    #[inline]
    pub const fn new(rows: usize, payload_bytes: usize) -> Self {
        Self {
            rows,
            payload_bytes,
        }
    }

    #[inline]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub const fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }
}

impl AllocLayout for Utf8BufferLayout {
    type Output = AdmittedUtf8Builder;

    #[inline]
    fn exact_bytes(&self) -> Result<u128> {
        let offsets_len = self
            .rows
            .checked_add(1)
            .ok_or_else(|| capacity_overflow("string offsets"))?;
        let offsets_bytes = BufferLayout::<i64>::new(offsets_len).exact_bytes()?;
        let data_bytes = BufferLayout::<u8>::new(self.payload_bytes).exact_bytes()?;
        offsets_bytes
            .checked_add(data_bytes)
            .ok_or_else(|| capacity_overflow("string buffer"))
    }

    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        let offsets_len = self
            .rows
            .checked_add(1)
            .ok_or_else(|| capacity_overflow("string offsets"))?;
        let header_bytes = (Buffer::<i64>::VEC_OWNER_BYTES as u128)
            + if self.payload_bytes > 0 {
                Buffer::<u8>::VEC_OWNER_BYTES as u128
            } else {
                0
            };
        let headers = HeaderDebit::carve(&mut sink.with_role("buffer owner"), header_bytes)?;
        let mut offsets = sink.with_role("string offsets").vec::<i64>(offsets_len)?;
        offsets.push_reserved(0);
        let data = sink.with_role("string bytes").vec::<u8>(self.payload_bytes)?;
        Ok(AdmittedUtf8Builder {
            offsets,
            data,
            rows: self.rows,
            headers,
        })
    }
}

/// Exact layout for one [`AdmittedArc<T>`] control block + payload.
pub struct ArcLayout<T> {
    _t: PhantomData<T>,
}

impl<T> Clone for ArcLayout<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for ArcLayout<T> {}
impl<T> Default for ArcLayout<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}
impl<T> fmt::Debug for ArcLayout<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ArcLayout")
    }
}

impl<T> ArcLayout<T> {
    #[inline]
    pub const fn new() -> Self {
        Self { _t: PhantomData }
    }
}

impl<T> AllocLayout for ArcLayout<T> {
    type Output = ArcSlot<T>;

    #[inline]
    fn exact_bytes(&self) -> Result<u128> {
        Ok(AdmittedArc::<T>::allocation_bytes())
    }

    #[inline]
    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        AdmittedArc::<T>::try_alloc_slot(sink)
    }
}

/// Exact layout for an [`AdmittedHashMap<K, V, S>`] backed by `hashbrown = "=0.15.5"`.
pub struct HashMapLayout<K, V, S = SeededHashBuilder> {
    cap: usize,
    _m: PhantomData<(K, V, S)>,
}

impl<K, V, S> Clone for HashMapLayout<K, V, S> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<K, V, S> Copy for HashMapLayout<K, V, S> {}
impl<K, V, S> fmt::Debug for HashMapLayout<K, V, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HashMapLayout")
            .field("cap", &self.cap)
            .finish()
    }
}

impl<K, V, S> HashMapLayout<K, V, S> {
    #[inline]
    pub const fn new(cap: usize) -> Self {
        Self {
            cap,
            _m: PhantomData,
        }
    }

    #[inline]
    pub const fn cap(&self) -> usize {
        self.cap
    }
}

impl<K: Eq + Hash, V, S: BuildHasher + Default> AllocLayout for HashMapLayout<K, V, S> {
    type Output = AdmittedHashMap<K, V, S>;

    #[inline]
    fn exact_bytes(&self) -> Result<u128> {
        checked_hashbrown_table_bytes(
            self.cap,
            std::mem::size_of::<(K, V)>(),
            std::mem::align_of::<(K, V)>(),
            "hash map",
        )
    }

    #[inline]
    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        sink.hash_map::<K, V, S>(self.cap)
    }
}

/// Exact layout for an [`AdmittedHashSet<T, S>`] backed by `hashbrown = "=0.15.5"`.
pub struct HashSetLayout<T, S = SeededHashBuilder> {
    cap: usize,
    _m: PhantomData<(T, S)>,
}

impl<T, S> Clone for HashSetLayout<T, S> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, S> Copy for HashSetLayout<T, S> {}
impl<T, S> fmt::Debug for HashSetLayout<T, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HashSetLayout")
            .field("cap", &self.cap)
            .finish()
    }
}

impl<T, S> HashSetLayout<T, S> {
    #[inline]
    pub const fn new(cap: usize) -> Self {
        Self {
            cap,
            _m: PhantomData,
        }
    }

    #[inline]
    pub const fn cap(&self) -> usize {
        self.cap
    }
}

impl<T: Eq + Hash, S: BuildHasher + Default> AllocLayout for HashSetLayout<T, S> {
    type Output = AdmittedHashSet<T, S>;

    #[inline]
    fn exact_bytes(&self) -> Result<u128> {
        checked_hashbrown_table_bytes(
            self.cap,
            std::mem::size_of::<T>(),
            std::mem::align_of::<T>(),
            "hash set",
        )
    }

    #[inline]
    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        sink.hash_set::<T, S>(self.cap)
    }
}

/// Exact layout for attaching a `volas_numeric::SpillBudget`, including the
/// promoted `AdmittedArc<StateLock<CreditInner>>` and `PreReservedSpill` headers (`V-03`).
#[derive(Clone, Copy, Debug, Default)]
pub struct WideSpillLayout;

impl WideSpillLayout {
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl AllocLayout for WideSpillLayout {
    type Output = volas_numeric::SpillBudget;

    #[inline]
    fn exact_bytes(&self) -> Result<u128> {
        Ok(WIDE_SPILL_EXACT_BYTES)
    }

    #[inline]
    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        sink.admit_wide_spill()
    }
}

/// Exact layout for an external reservation (Arrow / Python / DLPack / NumPy).
#[derive(Clone, Copy, Debug)]
pub struct ExternalLayout {
    count: usize,
    bytes: u128,
}

impl ExternalLayout {
    #[inline]
    pub const fn new(count: usize, bytes: u128) -> Self {
        Self { count, bytes }
    }

    #[inline]
    pub const fn count(&self) -> usize {
        self.count
    }

    #[inline]
    pub const fn bytes(&self) -> u128 {
        self.bytes
    }
}

impl AllocLayout for ExternalLayout {
    type Output = MemoryReservation;

    #[inline]
    fn exact_bytes(&self) -> Result<u128> {
        Ok(self.bytes)
    }

    #[inline]
    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        sink.reserve(self.count, self.bytes)
    }
}
