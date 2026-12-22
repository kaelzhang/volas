//! Single-write indicator output buffers.
//!
//! An indicator builds an `n`-long `f64` column: a NaN warm-up prefix, then the
//! valid region. The fast way to fill it writes each slot exactly once. The old
//! `Vec::with_capacity(n)` + `unsafe set_len(n)` did that, but left a window where
//! a missed write would read uninitialized memory — silent garbage in a live
//! signal. The safe-but-slower replacement,
//! `vec![f64::NAN; n]` then overwrite, writes the valid region twice: a redundant
//! NaN memset over `[lookback, n)` plus the real value.
//!
//! [`OutBuf`] gets the single-write speed back without the hazard. It hands the
//! caller `n` uninitialized slots (via [`OutBuf::writable`] or [`OutBuf::set`])
//! and `set_len`s only in [`OutBuf::finish`]. In debug / test builds it first
//! poisons every valid slot and then asserts none survived, so a future code path
//! that forgets a slot aborts the test deterministically — regardless of what the
//! allocator happened to hand out. Release builds compile the poison + assert
//! away (`debug_assertions` off), so the generated code is identical to the
//! retired `set_len` pattern.
//!
//! Pair this with `MallocPreScribble=1` (macOS) / `MALLOC_PERTURB_` (glibc) when
//! running the suite, and `cargo miri test` in CI, for three independent,
//! luck-free guards against an unwritten slot.

use std::collections::VecDeque;
use std::ops::{Deref, DerefMut};

use volas_core::budget::{
    capacity_overflow, reservation_error, try_alloc_exact_deque, try_alloc_exact_vec,
    try_grow_exact_deque, MemoryBudget, MemoryHold, MemoryReservation, OwnerDescriptor, OwnerId,
};
#[allow(unused_imports)]
pub(crate) use volas_core::budget::{
    carve_vec_hold, exact_array_bytes, try_extend_exact_vec, try_grow_exact_vec,
    try_push_exact_vec,
};
use volas_core::{Buffer, Column, Element, Result, Validity, VolasError};
use volas_numeric::{window::WideWindowError, SpillBudget};

/// Drop `vec` strictly BEFORE shrinking `res` by its allocated capacity (AR7 §5.2).
#[inline]
pub(crate) fn drop_vec<T>(vec: Vec<T>, res: &mut MemoryReservation) {
    let bytes = exact_array_bytes::<T>(vec.capacity());
    drop(vec);
    res.shrink(bytes);
}

/// Drop `deque` strictly BEFORE shrinking `res` by its allocated capacity (AR7 §5.2).
#[inline]
pub(crate) fn drop_deque<T>(deque: VecDeque<T>, res: &mut MemoryReservation) {
    let bytes = exact_array_bytes::<T>(deque.capacity());
    drop(deque);
    res.shrink(bytes);
}

/// Carve an immutable [`MemoryHold`] matching `deque.capacity() * size_of::<T>()` from `res`.
#[inline]
pub(crate) fn carve_deque_hold<T>(
    deque: &VecDeque<T>,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<MemoryHold> {
    let bytes = exact_array_bytes::<T>(deque.capacity());
    if bytes == 0 {
        return Ok(MemoryHold::empty());
    }
    res.carve_retained(bytes, role)?.into_hold()
}

/// Append a single [`OwnerDescriptor`] to `out`, returning an allocator failure on OOM.
#[inline]
pub(crate) fn push_owner(out: &mut Vec<OwnerDescriptor>, desc: OwnerDescriptor) -> Result<()> {
    out.try_reserve(1)
        .map_err(|_| VolasError::allocator_failure(1, "indicator owner descriptors"))?;
    out.push(desc);
    Ok(())
}

/// Emit an [`OwnerDescriptor`] for a [`MemoryHold`]-backed buffer when `bytes > 0`.
#[inline]
pub(crate) fn collect_hold_owner(
    owner_id: OwnerId,
    hold: &MemoryHold,
    bytes: u64,
    out: &mut Vec<OwnerDescriptor>,
) -> Result<()> {
    if bytes > 0 {
        push_owner(out, OwnerDescriptor::from_hold(owner_id, hold, bytes))?;
    }
    Ok(())
}

/// Exact-capacity `Vec<T>` paired with its AR7 [`MemoryHold`].
///
/// Field order is load-bearing (AR7 §5.2): `data` drops strictly BEFORE `hold` refunds.
#[derive(Debug)]
pub struct HeldVec<T> {
    data: Vec<T>,
    hold: MemoryHold,
    owner_id: Option<OwnerId>,
}

impl<T> Default for HeldVec<T> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl<T> HeldVec<T> {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            data: Vec::new(),
            hold: MemoryHold::empty(),
            owner_id: None,
        }
    }

    pub(crate) fn try_alloc(
        cap: usize,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<Self> {
        let data = try_alloc_exact_vec::<T>(cap, res, role)?;
        Self::try_from_vec_carved(data, res, role)
    }

    pub(crate) fn try_from_vec_carved(
        data: Vec<T>,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<Self> {
        let bytes = exact_array_bytes::<T>(data.capacity());
        let hold = match carve_vec_hold(&data, res, role) {
            Ok(h) => h,
            Err(err) => {
                drop(data);
                res.shrink(bytes);
                return Err(err);
            }
        };
        let owner_id = (bytes > 0).then(OwnerId::next);
        Ok(Self {
            data,
            hold,
            owner_id,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.data.capacity()
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self.data.as_slice()
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.data.as_mut_slice()
    }

    #[inline]
    pub fn into_parts(self) -> (Vec<T>, MemoryHold) {
        (self.data, self.hold)
    }

    pub(crate) fn collect_owner(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        let bytes = exact_array_bytes::<T>(self.data.capacity());
        if bytes > 0 {
            debug_assert!(
                self.owner_id.is_some(),
                "non-empty HeldVec must carry an OwnerId"
            );
            if let Some(owner_id) = self.owner_id {
                push_owner(out, OwnerDescriptor::from_hold(owner_id, &self.hold, bytes))?;
            }
        }
        Ok(())
    }

    /// Grow capacity to exact `new_cap`, covering both old and new storage simultaneously
    /// on `res` until the old buffer is dropped and refunded (AR7 §2.1, §5.2).
    pub(crate) fn try_grow(
        &mut self,
        new_cap: usize,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<()> {
        if new_cap <= self.data.capacity() || std::mem::size_of::<T>() == 0 {
            return Ok(());
        }
        // Complete allocation + MemoryHold carve BEFORE moving elements out of `self.data`,
        // so any failure leaves `self` completely intact (AR-01).
        let mut next = Self::try_alloc(new_cap, res, role)?;
        next.data.append(&mut self.data);
        let old = std::mem::replace(self, next);
        drop(old);
        Ok(())
    }

    pub(crate) fn try_push(
        &mut self,
        value: T,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<()> {
        if self.data.len() == self.data.capacity() && std::mem::size_of::<T>() > 0 {
            let needed = self
                .data
                .len()
                .checked_add(1)
                .ok_or_else(|| capacity_overflow(role))?;
            let next_cap = needed.max(self.data.capacity().saturating_mul(2));
            self.try_grow(next_cap, res, role)?;
        }
        self.data.push(value);
        Ok(())
    }
}

/// Owning iterator over [`HeldVec<T>`] keeping its [`MemoryHold`] live until
/// the backing buffer drops strictly before the hold (AR7 §5.2).
pub struct HeldVecIntoIter<T> {
    iter: std::vec::IntoIter<T>,
    _hold: MemoryHold,
}

impl<T> Iterator for HeldVecIntoIter<T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.iter.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<T> ExactSizeIterator for HeldVecIntoIter<T> {}

impl<T> IntoIterator for HeldVec<T> {
    type Item = T;
    type IntoIter = HeldVecIntoIter<T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        HeldVecIntoIter {
            iter: self.data.into_iter(),
            _hold: self.hold,
        }
    }
}

/// Exact-capacity `VecDeque<T>` paired with its AR7 [`MemoryHold`].
///
/// Field order is load-bearing (AR7 §5.2): `data` drops strictly BEFORE `_hold` refunds.
#[derive(Debug)]
pub(crate) struct HeldDeque<T> {
    data: VecDeque<T>,
    _hold: MemoryHold,
}

impl<T> HeldDeque<T> {
    pub(crate) fn try_alloc(
        cap: usize,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<Self> {
        let data = try_alloc_exact_deque::<T>(cap, res, role)?;
        let bytes = exact_array_bytes::<T>(data.capacity());
        let hold = match carve_deque_hold(&data, res, role) {
            Ok(h) => h,
            Err(err) => {
                drop(data);
                res.shrink(bytes);
                return Err(err);
            }
        };
        Ok(Self { data, _hold: hold })
    }

    pub(crate) fn into_parts(self) -> (VecDeque<T>, MemoryHold) {
        (self.data, self._hold)
    }
}

impl<T> Deref for HeldDeque<T> {
    type Target = VecDeque<T>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<T> DerefMut for HeldDeque<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

/// Allocate a `VecDeque<T>` with exact admitted capacity and its paired [`MemoryHold`].
pub(crate) fn alloc_deque<T>(
    count: usize,
    res: &mut MemoryReservation,
) -> Result<(VecDeque<T>, MemoryHold)> {
    Ok(HeldDeque::try_alloc(count, res, "window entries")?.into_parts())
}

/// Allocate a `Vec<f64>` of `len` elements filled with `fill`, admitted on `res`.
#[inline]
pub(crate) fn alloc_filled(
    res: &mut MemoryReservation,
    len: usize,
    fill: f64,
    role: &'static str,
) -> Result<Vec<f64>> {
    let mut values = try_alloc_exact_vec::<f64>(len, res, role)?;
    values.resize(len, fill);
    Ok(values)
}

/// Push onto a `VecDeque<T>` backed by `res`, growing with exact-capacity accounting.
#[inline]
pub(crate) fn try_push_back_exact_deque<T>(
    deque: &mut VecDeque<T>,
    value: T,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<()> {
    if deque.len() == deque.capacity() && std::mem::size_of::<T>() > 0 {
        let needed = deque
            .len()
            .checked_add(1)
            .ok_or_else(|| capacity_overflow(role))?;
        let next_cap = needed.max(deque.capacity().saturating_mul(2)).max(4);
        try_grow_exact_deque(deque, next_cap, res, role)?;
    }
    deque.push_back(value);
    Ok(())
}

/// Admit and construct `N` compact `SlidingWideSum` rings under `spill`.
pub(crate) fn admit_wide_rings<'a, const N: usize>(
    period: usize,
    spill: &'a SpillBudget,
    res: &MemoryReservation,
    role: &'static str,
) -> Result<[volas_numeric::window::SlidingWideSum<'a>; N]> {
    crate::params::validate_period(period)?;
    if period as u64 > volas_core::numeric::F64_EXACT_INT {
        return Err(VolasError::Value(format!("invalid {role} window")));
    }
    let per_ring = volas_numeric::window::SlidingWideSum::compact_storage(period)
        .ok_or_else(|| capacity_overflow(role))?;
    let mut rings: [Option<volas_numeric::window::SlidingWideSum<'a>>; N] = [const { None }; N];
    for ring in &mut rings {
        let next = volas_numeric::window::SlidingWideSum::try_new(period, per_ring, spill)
            .map_err(|err| wide_window_error(res, role, err))?;
        *ring = Some(next);
    }
    Ok(rings.map(|ring| ring.expect("initialized ring")))
}

pub(crate) static INLINE_SPILL: SpillBudget = SpillBudget::new(0);

/// Create a dynamic AR7 [`SpillBudget`] backed by `res`'s shared ledger.
pub(crate) fn dynamic_spill(res: &MemoryReservation, role: &'static str) -> Result<SpillBudget> {
    let budget = res
        .budget()
        .ok_or_else(|| VolasError::allocator_failure(1, role))?;
    budget.try_spill_budget(role)
}

/// Lazily attach a ledger-backed dynamic spill budget on first wide recovery.
pub(crate) fn lazy_spill<'a>(
    slot: &'a std::cell::OnceCell<Result<SpillBudget>>,
    res: &MemoryReservation,
    role: &'static str,
) -> Result<&'a SpillBudget> {
    slot.get_or_init(|| dynamic_spill(res, role))
        .as_ref()
        .map_err(Clone::clone)
}

/// Map a [`WideWindowError`] failure to a [`VolasError`], reporting the
/// reservation's parent budget cap and origin on spill exhaustion.
#[cold]
#[inline(never)]
pub(crate) fn wide_window_error(
    res: &MemoryReservation,
    role: &str,
    err: WideWindowError,
) -> VolasError {
    match err {
        WideWindowError::Memory => res.spill_refusal_error(role),
        WideWindowError::Invalid => VolasError::Value(format!("invalid {role} window")),
        WideWindowError::Capacity => capacity_overflow(role),
        WideWindowError::Allocation(count) => reservation_error(count, role),
    }
}

pub(crate) fn missing_prefix_validity(len: usize, missing: usize) -> Validity {
    if missing == 0 {
        Validity::dense()
    } else {
        Validity::missing_prefix(len, missing.min(len))
    }
}

/// Atomically publish a `Vec<T>` already admitted on `res` into a [`Buffer<T>`].
pub(crate) fn finish_vec_buffer<T: Element>(
    vec: Vec<T>,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<Buffer<T>> {
    let bytes = exact_array_bytes::<T>(vec.capacity());
    let carved = match res.carve_retained(bytes, role) {
        Ok(c) => c,
        Err(err) => {
            drop(vec);
            res.shrink(bytes);
            return Err(err);
        }
    };
    Buffer::try_from_vec_with_reservation(vec, carved)
}

pub(crate) fn f64_column_from_vec(
    values: Vec<f64>,
    validity: Validity,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<Column> {
    let buffer = finish_vec_buffer(values, res, role)?;
    Column::from_f64_buffer(buffer, validity)
}

pub(crate) fn bool_column_from_vec(
    values: Vec<bool>,
    validity: Validity,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<Column> {
    let buffer = finish_vec_buffer(values, res, role)?;
    Column::from_bool_buffer(buffer, validity)
}

pub(crate) fn i64_column_from_vec(
    values: Vec<i64>,
    validity: Validity,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<Column> {
    let buffer = finish_vec_buffer(values, res, role)?;
    Column::from_i64_buffer(buffer, validity)
}

/// Lifetime-free validity accumulator for loops that also borrow `&mut MemoryReservation`
/// between row pushes. Allocates a packed word bitmap lazily on the first interior null.
pub(crate) struct LazyValidity {
    len: usize,
    seen: usize,
    saw_valid: bool,
    prefix_missing: usize,
    words: Option<Vec<u64>>,
}

impl LazyValidity {
    #[inline]
    pub(crate) fn new(len: usize) -> Self {
        Self {
            len,
            seen: 0,
            saw_valid: false,
            prefix_missing: 0,
            words: None,
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, valid: bool, res: &mut MemoryReservation) -> Result<()> {
        let row = self.seen;
        self.seen += 1;
        if let Some(bits) = &mut self.words {
            if valid {
                bits[row / 64] |= 1u64 << (row % 64);
            }
        } else if valid {
            self.saw_valid = true;
        } else if !self.saw_valid {
            self.prefix_missing += 1;
        } else {
            let word_count = self.len.div_ceil(64);
            let mut bits = try_alloc_exact_vec::<u64>(word_count, res, "validity words")?;
            bits.resize(word_count, 0u64);
            for prev in self.prefix_missing..row {
                bits[prev / 64] |= 1u64 << (prev % 64);
            }
            self.words = Some(bits);
        }
        Ok(())
    }

    pub(crate) fn finish(self, res: &mut MemoryReservation) -> Result<Validity> {
        if let Some(bits) = self.words {
            let bytes = exact_array_bytes::<u64>(bits.capacity());
            let carved = match res.carve_retained(bytes, "validity words") {
                Ok(c) => c,
                Err(err) => {
                    drop(bits);
                    res.shrink(bytes);
                    return Err(err);
                }
            };
            Validity::from_words_funded(bits, self.len, carved)
        } else if self.prefix_missing == 0 {
            Ok(Validity::dense())
        } else {
            Ok(Validity::missing_prefix(self.len, self.prefix_missing))
        }
    }
}

/// Contiguous f64 slice either borrowed from a column or materialized into an admitted buffer.
pub(crate) enum ContiguousSlice<'a> {
    Borrowed(&'a [f64]),
    Owned(Vec<f64>),
}

impl ContiguousSlice<'_> {
    #[inline]
    pub(crate) fn drop_in(self, res: &mut MemoryReservation) {
        if let Self::Owned(vec) = self {
            drop_vec(vec, res);
        }
    }
}

impl std::ops::Deref for ContiguousSlice<'_> {
    type Target = [f64];

    #[inline]
    fn deref(&self) -> &[f64] {
        match self {
            Self::Borrowed(slice) => slice,
            Self::Owned(vec) => vec.as_slice(),
        }
    }
}

pub(crate) fn drop_contiguous_array<const N: usize>(
    slices: [ContiguousSlice<'_>; N],
    res: &mut MemoryReservation,
) {
    for slice in slices {
        slice.drop_in(res);
    }
}

pub(crate) fn contiguous_input<'a>(
    input: &'a Column,
    res: &mut MemoryReservation,
) -> Result<ContiguousSlice<'a>> {
    if let Some(data) = input.as_f64() {
        return Ok(ContiguousSlice::Borrowed(data));
    }
    let mut data = try_alloc_exact_vec::<f64>(input.len(), res, "contiguous input")?;
    for row in 0..input.len() {
        data.push(input.get_f64(row));
    }
    Ok(ContiguousSlice::Owned(data))
}

fn stage_into<'a>(
    inputs: &[&'a Column],
    staged: &mut [ContiguousSlice<'a>],
    res: &mut MemoryReservation,
) -> Result<()> {
    for (i, input) in inputs.iter().take(staged.len()).enumerate() {
        match contiguous_input(input, res) {
            Ok(slice) => staged[i] = slice,
            Err(err) => {
                for slice in &mut staged[..i] {
                    std::mem::replace(slice, ContiguousSlice::Borrowed(&[])).drop_in(res);
                }
                return Err(err);
            }
        }
    }
    Ok(())
}

pub(crate) fn stage_contiguous_inputs<'a, const N: usize>(
    inputs: [&'a Column; N],
    res: &mut MemoryReservation,
) -> Result<[ContiguousSlice<'a>; N]> {
    let mut staged: [ContiguousSlice<'a>; N] =
        std::array::from_fn(|_| ContiguousSlice::Borrowed(&[]));
    stage_into(&inputs, &mut staged, res)?;
    Ok(staged)
}

pub(crate) fn stage_contiguous_slice<'a>(
    inputs: &[&'a Column],
    res: &mut MemoryReservation,
) -> Result<[ContiguousSlice<'a>; 8]> {
    let mut staged: [ContiguousSlice<'a>; 8] =
        std::array::from_fn(|_| ContiguousSlice::Borrowed(&[]));
    stage_into(inputs, &mut staged, res)?;
    Ok(staged)
}

/// Publish a contiguous batch kernel whose result is allocated on `res`.
pub(crate) fn dense_batch_output(
    rows: usize,
    lookback: usize,
    budget: &MemoryBudget,
    calculate: impl FnOnce(&mut MemoryReservation) -> Result<Vec<f64>>,
) -> Result<Column> {
    try_dense_batch_output(rows, lookback, budget, |res| calculate(res).map(Some))
        .map(|column| column.expect("the batch calculation provides its output"))
}

/// Release the output reservation if a value-only kernel needs recovery.
pub(crate) fn try_dense_batch_output(
    rows: usize,
    lookback: usize,
    budget: &MemoryBudget,
    calculate: impl FnOnce(&mut MemoryReservation) -> Result<Option<Vec<f64>>>,
) -> Result<Option<Column>> {
    let role = "contiguous indicator column bytes";
    let mut res = budget.try_reserve(0, role)?;
    let missing = lookback.min(rows);
    let mut values = if rows <= lookback {
        alloc_filled(&mut res, rows, 0.0, role)?
    } else {
        let Some(values) = calculate(&mut res)? else {
            return Ok(None);
        };
        if values.len() != rows {
            return Err(VolasError::Value("incomplete contiguous indicator output".into()));
        }
        values
    };
    values[..missing].fill(0.0);
    let validity = missing_prefix_validity(rows, missing);
    let column = f64_column_from_vec(values, validity, &mut res, role)?;
    Ok(Some(column))
}

/// A NaN with a recognisable payload — never a legitimate indicator value (warm-up
/// is the canonical `f64::NAN`, `0x7ff8_0000_0000_0000`; outputs are finite or that
/// NaN), so a surviving poison slot is unambiguously an unwritten one.
#[cfg(debug_assertions)]
const POISON: f64 = f64::from_bits(0x7ff8_0000_dead_beef);

/// A single-write output buffer with `vec![f64::NAN; n]`-style ergonomics.
/// `[0, warm)` is NaN; the valid region `[warm, n)` is written once each via
/// [`OutBuf::set`] or [`OutBuf::writable`], then [`OutBuf::finish`] yields the column.
///
/// Release codegen matches the retired `set_len` pattern (no prefill memset of the
/// valid region, raw stores). The Vec stays empty until `finish`. Debug poisons the valid region and `finish` asserts none
/// survived, so a missed slot is a deterministic test failure rather than UB. Pair with
/// `MallocPreScribble=1` / `cargo miri test` for luck-free coverage.
pub(crate) struct OutBuf {
    v: Vec<f64>,
    n: usize,
    #[cfg(debug_assertions)]
    warm: usize,
}

impl OutBuf {
    /// Initialize the warm-up of a result already reserved by its caller.
    #[inline]
    pub(crate) fn from_reserved(mut v: Vec<f64>, n: usize, warm: usize) -> Self {
        assert!(v.is_empty() && v.capacity() >= n);
        let warm = warm.min(n);
        for slot in &mut v.spare_capacity_mut()[..warm] {
            slot.write(f64::NAN);
        }
        #[cfg(debug_assertions)]
        for slot in &mut v.spare_capacity_mut()[warm..n] {
            slot.write(POISON);
        }
        Self { v, n, #[cfg(debug_assertions)] warm }
    }

    /// Reuse output already reserved and initialized by the pass sink.
    #[inline]
    pub(crate) fn from_initialized(v: Vec<f64>, _warm: usize) -> Self {
        let n = v.len();
        #[cfg(debug_assertions)]
        let (mut v, warm) = (v, _warm.min(n));
        #[cfg(debug_assertions)]
        v[warm..].fill(POISON);
        Self { v, n, #[cfg(debug_assertions)] warm }
    }

    /// A writable span within the extent fixed when the output was reserved.
    #[inline]
    pub(crate) fn writable(&mut self, range: std::ops::Range<usize>) -> &mut [std::mem::MaybeUninit<f64>] {
        // SAFETY: the allocation owns n aligned slots, and MaybeUninit permits
        // addressing the unwritten portion. The returned borrow is exclusive.
        let words = unsafe { std::slice::from_raw_parts_mut(self.v.as_mut_ptr().cast(), self.n) };
        &mut words[range]
    }

    /// Write valid slot `i` (`warm <= i < n`) exactly once — a raw store: no bounds
    /// check and no `&mut` to uninitialised memory.
    ///
    /// # Safety
    ///
    /// `i < n`, the length this buffer was created with. The kernel's loop bounds
    /// must prove it; nothing checks it in a release build.
    #[inline]
    pub(crate) unsafe fn set(&mut self, i: usize, val: f64) {
        debug_assert!(i < self.n, "OutBuf::set out of range");
        // SAFETY: `i < n <= capacity`; `f64` is `Copy` so the uninitialised prior value
        // is not dropped.
        unsafe {
            self.v.as_mut_ptr().add(i).write(val);
        }
    }

    /// Borrow the complete buffer after the kernel has written every slot.
    ///
    /// # Safety
    ///
    /// All `n` slots must have been initialized.
    #[inline]
    pub(crate) unsafe fn initialized(&self) -> &[f64] {
        // SAFETY: the allocation owns n slots, initialized by the caller.
        unsafe { std::slice::from_raw_parts(self.v.as_ptr(), self.n) }
    }

    /// Yield the finished column, asserting (debug) that every valid slot was written.
    ///
    /// # Safety
    ///
    /// Every slot in `self.warm..self.n` must have been initialized before calling `finish`.
    #[inline]
    pub(crate) unsafe fn finish(mut self) -> Vec<f64> {
        #[cfg(debug_assertions)]
        {
            let p = self.v.as_ptr();
            for i in self.warm..self.n {
                // SAFETY: poisoned at `warmup`, so initialised to read back in debug.
                let bits = unsafe { *p.add(i) }.to_bits();
                assert!(
                    bits != POISON.to_bits(),
                    "indicator output slot {i} of {} left unwritten (OutBuf contract)",
                    self.n
                );
            }
        }
        // SAFETY: the warm-up and the kernel have written every reserved slot.
        // Until this point the Vec length is zero, including during unwinding.
        unsafe { self.v.set_len(self.n); }
        self.v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outbuf_does_not_expose_uninitialized_elements() {
        let out = OutBuf::from_reserved(Vec::with_capacity(5), 5, 2);
        assert_eq!(out.v.len(), 0);
    }

    #[test]
    fn outbuf_set_and_finish() {
        let mut out = OutBuf::from_reserved(Vec::with_capacity(5), 5, 2);
        for i in 2..5 {
            // SAFETY: `i < 5`, the buffer's length.
            unsafe { out.set(i, i as f64 * 10.0) };
        }
        // SAFETY: all slots in warm..n were written above.
        let v = unsafe { out.finish() };
        assert!(v[0].is_nan() && v[1].is_nan());
        assert_eq!(&v[2..], &[20.0, 30.0, 40.0]);
    }

    #[test]
    fn held_vec_try_grow_preserves_elements_on_budget_failure() {
        let ample = MemoryBudget::with_cap_and_quantum(4096, 1);
        let mut ample_res = ample.try_reserve(0, "held_vec test").unwrap();
        let mut vec = HeldVec::<u64>::try_alloc(2, &mut ample_res, "held_vec test").unwrap();
        vec.try_push(11, &mut ample_res, "held_vec test").unwrap();
        vec.try_push(22, &mut ample_res, "held_vec test").unwrap();

        let tight = MemoryBudget::with_cap_and_quantum(16, 1);
        let mut tight_res = tight.try_reserve(0, "held_vec test").unwrap();
        assert!(vec.try_grow(8, &mut tight_res, "held_vec test").is_err());
        assert_eq!(vec.as_slice(), &[11, 22]);
        assert_eq!(vec.capacity(), 2);
        assert_eq!(tight_res.logical_bytes(), 0);
        assert_eq!(tight.report().reserved_bytes, 0);

        vec.try_grow(8, &mut ample_res, "held_vec test").unwrap();
        assert_eq!(vec.as_slice(), &[11, 22]);
        assert_eq!(vec.capacity(), 8);
        drop(vec);
        drop(ample_res);
        assert_eq!(ample.report().reserved_bytes, 0);
    }

    #[test]
    fn outbuf_writable_span_walk() {
        let mut out = OutBuf::from_reserved(Vec::with_capacity(4), 4, 1);
        for (offset, slot) in out.writable(1..4).iter_mut().enumerate() {
            slot.write((offset + 1) as f64);
        }
        // SAFETY: all slots in warm..n were written above.
        let v = unsafe { out.finish() };
        assert!(v[0].is_nan());
        assert_eq!(&v[1..], &[1.0, 2.0, 3.0]);
    }

    #[test]
    #[should_panic(expected = "left unwritten")]
    #[cfg(debug_assertions)]
    fn outbuf_catches_a_missed_slot() {
        let mut out = OutBuf::from_reserved(Vec::with_capacity(3), 3, 0);
        // SAFETY: both rows are below the buffer's length 3.
        unsafe {
            out.set(0, 1.0);
            out.set(2, 3.0); // skip slot 1
        }
        // SAFETY: test exercises the debug poison assertion; all slots initialized in release.
        let _ = unsafe { out.finish() };
    }

    #[test]
    fn outbuf_from_reserved_handles_empty_and_clamped_warmup() {
        let empty = OutBuf::from_reserved(Vec::new(), 0, 0);
        // SAFETY: zero-length buffer has no valid slots to initialize.
        assert_eq!(unsafe { empty.finish() }, Vec::<f64>::new());

        let all_warm = OutBuf::from_reserved(Vec::with_capacity(3), 3, 10);
        // SAFETY: warmup clamps to n = 3, initializing all slots to NaN.
        let values = unsafe { all_warm.finish() };
        assert_eq!(values.len(), 3);
        assert!(values.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn outbuf_from_initialized_and_initialized_borrow() {
        let mut out = OutBuf::from_initialized(vec![f64::NAN; 4], 2);
        // SAFETY: indices 2 and 3 are within the buffer length 4.
        unsafe {
            out.set(2, 10.0);
            out.set(3, 20.0);
            assert_eq!(&out.initialized()[2..], &[10.0, 20.0]);
        }
        // SAFETY: warmup [0..2) is NaN and valid [2..4) was written above.
        let v = unsafe { out.finish() };
        assert!(v[0].is_nan() && v[1].is_nan());
        assert_eq!(&v[2..], &[10.0, 20.0]);
    }

    #[test]
    #[should_panic(expected = "left unwritten")]
    #[cfg(debug_assertions)]
    fn outbuf_from_initialized_catches_a_missed_slot() {
        let mut out = OutBuf::from_initialized(vec![0.0; 3], 0);
        // SAFETY: both rows are below the buffer's length 3.
        unsafe {
            out.set(0, 1.0);
            out.set(2, 3.0); // skip slot 1
        }
        // SAFETY: test exercises the debug poison assertion; all slots initialized in release.
        let _ = unsafe { out.finish() };
    }
}
