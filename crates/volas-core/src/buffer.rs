//! [`Buffer<T>`]: a typed, contiguous value buffer — a **view** (`ptr`, `len`) of
//! either a volas-owned growable allocation shared by every view cloned from it,
//! or a **guarded range** held zero-copy (e.g. an Arrow / NumPy buffer, or an
//! immutable copied slice slab).
//!
//! Reads go through a slice uniformly ([`Deref`] to `[T]`), so every kernel —
//! which already takes `&[T]` — is unaffected by where the bytes live. A view is a
//! snapshot: the rows it holds never change while it lives. A clone or an export
//! shares the allocation and keeps its own length, so the view that sits at the end
//! of the allocation appends in place into the spare capacity (no other view can
//! read those bytes), and only a write into rows another view can read copies
//! first (see `buffer/shared.rs` for the rule and its soundness argument). This is
//! the foundation for zero-copy ingest, zero-copy slicing, and zero-copy export.
//!
//! A float buffer also remembers whether it holds a NaN ([`Buffer::has_nan`]): the
//! fact is computed on the first query and kept until the values change. It lives in
//! the view, not in the shared allocation — the rows a view holds never change while
//! another view can read them, and every write goes through `&mut self` — so a clone
//! carries the fact, and the untracked writes ([`Buffer::tail_mut`],
//! [`Buffer::extend_from_slice`]) forget it. The tracked writes ([`Buffer::append`],
//! [`Buffer::set`]) keep it current in O(1) instead.
//!
//! The fact is only ever remembered for bytes volas owns. A zero-copy view of foreign
//! memory requires immutability: the producer and every alias must never write it
//! again for the guard lifetime. Borrowed bytes are conservatively scanned on every
//! query and never remembered; its first write copies it into an
//! owned buffer, which may then remember. What volas lends out zero-copy (DLPack,
//! Arrow) is read-only to the consumer, so owned bytes cannot change behind it.

use std::any::Any;
use std::fmt;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[path = "buffer/shared.rs"]
mod shared;
mod charge;
pub(crate) use charge::StorageCharge;
use crate::missing::{self, scan_nan, InputFact};
pub(crate) use shared::Appender;
use shared::{Allocation, SharedAllocation};

#[path = "buffer/input_fact.rs"]
mod input_fact;

/// Identity of the byte allocation charged to a resident frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum BufferAllocation {
    RustVec(usize),
    ForeignRange(usize, usize),
}

/// What keeps a view's bytes alive.
enum Owner<T> {
    /// A volas-owned growable allocation, shared by every view cloned from it.
    Shared(SharedAllocation<T>),
    /// The guard of a zero-copy range of foreign or immutable Rust-owned memory.
    Foreign(Arc<ForeignAllocation>),
}

struct ForeignAllocation {
    guard: Arc<dyn Any + Send + Sync>,
    #[allow(dead_code)]
    charge: StorageCharge,
    bytes: u128,
    header_charge: StorageCharge,
}

impl ForeignAllocation {
    const HEADER_BYTES: u128 = (size_of::<Self>() + 2 * size_of::<usize>()) as u128;
}

/// Whether the values hold a NaN: not yet known, known not to, or known to.
const UNKNOWN: u8 = 0;
const NO_NAN: u8 = 1;
const SOME_NAN: u8 = 2;
/// Unknown facts over checked immutable Rust-owned ranges may be remembered.
const IMMUTABLE_UNKNOWN: u8 = 5;
// A bounded immutable range was checked for the lower bound and did not meet it.
const TESTED_FLOOR: u8 = 0x80;

// The two unmasked facts each occupy a byte. The upper bits cache a
// validity-versioned observation; versions beyond the field are scanned.
const NAN_SHIFT: u32 = 0;
const INPUT_SHIFT: u32 = 8;
const VALID_SHIFT: u32 = 16;
const VALID_FIELDS: u64 = u64::MAX << VALID_SHIFT;

mod private {
    pub trait Sealed {}
    impl Sealed for () {}
    impl Sealed for std::sync::atomic::AtomicU64 {}
    impl Sealed for f64 {}
    impl Sealed for f32 {}
    impl Sealed for i64 {}
    impl Sealed for i32 {}
    impl Sealed for u8 {}
    impl Sealed for u64 {}
    impl Sealed for bool {}
}

/// Storage for a float buffer's facts. Non-floating buffers carry no memo.
pub trait NanFact: private::Sealed + Send + Sync {
    #[doc(hidden)]
    fn new(bits: u64) -> Self;
    #[doc(hidden)]
    fn load(&self) -> u64;
    #[doc(hidden)]
    fn update(&self, mask: u64, bits: u64);
}

impl NanFact for () {
    #[inline]
    fn new(_: u64) -> Self {}
    #[inline]
    fn load(&self) -> u64 {
        0
    }
    #[inline]
    fn update(&self, _: u64, _: u64) {}
}

impl NanFact for AtomicU64 {
    #[inline]
    fn new(bits: u64) -> Self {
        Self::new(bits)
    }

    #[inline]
    fn load(&self) -> u64 {
        self.load(Ordering::Relaxed)
    }

    #[inline]
    fn update(&self, mask: u64, bits: u64) {
        let _ = self.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
            Some((current & !mask) | bits)
        });
    }
}

/// A buffer element — plain data — with where its NaN fact lives.
pub trait Element: private::Sealed + Copy + 'static {
    #[doc(hidden)]
    type Nan: NanFact;
}

macro_rules! element {
    ($nan:ty: $($t:ty),*) => { $(impl Element for $t { type Nan = $nan; })* };
}
element!(AtomicU64: f64, f32);
element!((): i64, i32, u8, u64, bool);

/// A typed contiguous buffer: a view of a shared volas-owned allocation, or a
/// zero-copy borrow of foreign memory.
pub struct Buffer<T: Element> {
    /// The first value; valid for `len` reads for as long as `owner` lives.
    ptr: NonNull<T>,
    len: usize,
    owner: Owner<T>,
    /// The memoized NaN fact (`UNKNOWN` / `NO_NAN` / `SOME_NAN`) of a float buffer.
    facts: T::Nan,
}

// SAFETY: a foreign view is only constructed (via `from_foreign`) with a `Send + Sync`
// guard that owns the pointed-to memory, and a shared allocation is `Send + Sync`
// (see `buffer/shared.rs`); the elements are `T`, so the buffer is `Send`/`Sync`
// exactly when `T` is (the NaN fact is `Send + Sync` by its bound).
unsafe impl<T: Element + Send + Sync> Send for Buffer<T> {}
unsafe impl<T: Element + Send + Sync> Sync for Buffer<T> {}

impl<T: Element> Buffer<T> {
    fn with(ptr: NonNull<T>, len: usize, owner: Owner<T>, nan: u8) -> Self {
        Buffer {
            ptr,
            len,
            owner,
            facts: T::Nan::new(
                u64::from(nan)
                    | (u64::from(if nan == IMMUTABLE_UNKNOWN {
                        IMMUTABLE_UNKNOWN
                    } else {
                        UNKNOWN
                    }) << INPUT_SHIFT),
            ),
        }
    }

    #[inline]
    pub(crate) fn empty() -> Self {
        Buffer::with(
            NonNull::dangling(),
            0,
            Owner::Shared(SharedAllocation::empty()),
            UNKNOWN,
        )
    }

    /// An owned buffer from a `Vec` (the volas-computed path).
    #[inline]
    pub fn from_vec(v: Vec<T>) -> Self {
        let len = v.len();
        let alloc = Allocation::new(v);
        Buffer::with(
            alloc.ptr(),
            len,
            Owner::Shared(SharedAllocation::from_vec_owner(alloc)),
            UNKNOWN,
        )
    }

    /// A zero-copy borrow of foreign memory.
    ///
    /// # Safety
    /// `ptr` must point to `len` initialised, contiguous `T` that stay valid and
    /// immutable for as long as `guard` is alive; `guard` must own that allocation.
    /// The region must be a valid Rust slice, including the `isize::MAX` byte bound.
    #[doc(hidden)]
    #[inline]
    pub unsafe fn from_foreign(
        ptr: NonNull<T>,
        len: usize,
        guard: Arc<dyn Any + Send + Sync>,
    ) -> Self {
        Buffer::with(ptr, len, Owner::Foreign(Arc::new(ForeignAllocation {
            guard,
            charge: StorageCharge::default(),
            bytes: len as u128 * size_of::<T>() as u128,
            header_charge: StorageCharge::default(),
        })), UNKNOWN)
    }

    /// Number of elements in this buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether this buffer contains zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the contiguous elements as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `from_foreign` or checked `from_shared_range` gives a guard that
        // keeps these `len` initialized, immutable values alive; a shared allocation
        // keeps the rows of every view initialized and unwritten while another view
        // can read them (`buffer/shared.rs`), and this view's own writes need `&mut`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Pointer to the first element (valid for [`len`](Self::len) reads).
    #[doc(hidden)]
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.as_slice().as_ptr()
    }

    /// Whether the bytes are a guarded zero-copy view (immutable slab or foreign).
    #[doc(hidden)]
    #[inline]
    pub fn is_borrowed(&self) -> bool {
        matches!(self.owner, Owner::Foreign(_))
    }

    /// Whether this buffer owns or guards immutable Rust memory whose facts may be cached.
    #[inline]
    fn can_remember_facts(&self) -> bool {
        !self.is_borrowed() || self.nan_state() != UNKNOWN || self.input_state() != UNKNOWN
    }

    /// Allocated byte capacity of the backing buffer (including immutable slabs).
    #[inline]
    pub(crate) fn allocated_bytes(&self) -> u128 {
        let cap = match &self.owner {
            Owner::Shared(_) => self.capacity(),
            Owner::Foreign(owner) => return owner.bytes,
        };
        (cap as u128).saturating_mul(std::mem::size_of::<T>() as u128)
    }

    pub(crate) fn allocation_identity(&self) -> BufferAllocation {
        match &self.owner {
            Owner::Shared(_) => BufferAllocation::RustVec(
                self.owner.allocation().map_or(self.as_ptr() as usize, |owner| owner.ptr().as_ptr() as usize),
            ),
            Owner::Foreign(guard) if guard.guard.downcast_ref::<Vec<T>>().is_some() => {
                BufferAllocation::RustVec(Arc::as_ptr(&guard.guard).cast::<()>() as usize)
            }
            Owner::Foreign(_) => BufferAllocation::ForeignRange(
                self.as_ptr() as usize, self.len * std::mem::size_of::<T>(),
            ),
        }
    }

    #[inline]
    fn nan_state(&self) -> u8 {
        (self.facts.load() >> NAN_SHIFT) as u8
    }

    #[inline]
    fn set_nan_state(&self, state: u8) {
        self.facts
            .update(0xff << NAN_SHIFT, u64::from(state) << NAN_SHIFT);
    }

    #[inline]
    fn input_state(&self) -> u8 {
        (self.facts.load() >> INPUT_SHIFT) as u8
    }

    #[inline]
    fn set_input_state(&self, state: u8) {
        self.facts
            .update(0xff << INPUT_SHIFT, u64::from(state) << INPUT_SHIFT);
    }

    #[inline]
    fn forget_valid_float_facts(&mut self) {
        self.facts.update(VALID_FIELDS, 0);
    }

    #[inline]
    fn subrange_input_state(&self) -> u8 {
        let state = self.input_state() & !TESTED_FLOOR;
        InputFact::from_state(state)
            .and_then(InputFact::subrange)
            .map_or(UNKNOWN, |fact| fact as u8)
    }
}

impl<T: Element + Send + Sync + 'static> Buffer<T> {
    /// A checked zero-copy range of an immutable Rust-owned allocation. The guard
    /// owns the Vec; any external `Arc::make_mut` copies while this view exists.
    /// These immutable ranges remember their own NaN fact and materialize only their
    /// selected range on a write. Empty ranges are valid; invalid ranges are rejected.
    #[doc(hidden)]
    pub fn from_shared_range(owner: Arc<Vec<T>>, range: std::ops::Range<usize>) -> Option<Self> {
        let values = owner.get(range)?;
        // A slice reference always has a non-null aligned pointer, including when empty.
        let ptr = NonNull::new(values.as_ptr() as *mut T).expect("slice pointer");
        let len = values.len();
        let bytes = owner.capacity() as u128 * size_of::<T>() as u128;
        Some(Buffer::with(
            ptr,
            len,
            Owner::Foreign(Arc::new(ForeignAllocation {
                guard: owner,
                charge: StorageCharge::default(),
                bytes,
                header_charge: StorageCharge::default(),
            })),
            IMMUTABLE_UNKNOWN,
        ))
    }

    /// Carry only absence facts into a copied subrange. A present bad value may be
    /// outside the selected rows, so presence facts remain unknown.
    #[doc(hidden)]
    pub fn from_shared_known_range(
        owner: Arc<Vec<T>>,
        range: std::ops::Range<usize>,
        nan_free: bool,
        input: Option<InputFact>,
    ) -> Option<Self> {
        let absence = input.and_then(InputFact::subrange);
        #[cfg(debug_assertions)]
        if nan_free || absence.is_some() {
            if let Some(vals) = (&*owner as &dyn Any).downcast_ref::<Vec<f64>>() {
                if let Some(slice) = vals.get(range.clone()) {
                    debug_assert!(
                        !scan_nan(slice),
                        "from_shared_known_range claimed nan_free on NaN slice"
                    );
                    if let Some(fact) = absence {
                        debug_assert!(
                            slice.iter().all(|v| v.is_finite()),
                            "from_shared_known_range claimed {fact:?} on non-finite slice"
                        );
                    }
                }
            } else if let Some(vals) = (&*owner as &dyn Any).downcast_ref::<Vec<f32>>() {
                if let Some(slice) = vals.get(range.clone()) {
                    debug_assert!(
                        !slice.iter().any(|v| v.is_nan()),
                        "from_shared_known_range claimed nan_free on NaN slice"
                    );
                    if let Some(fact) = absence {
                        debug_assert!(
                            slice.iter().all(|v| v.is_finite()),
                            "from_shared_known_range claimed {fact:?} on non-finite slice"
                        );
                    }
                }
            }
        }
        let buffer = Self::from_shared_range(owner, range)?;
        if nan_free || absence.is_some() {
            buffer.set_nan_state(NO_NAN);
        }
        if let Some(fact) = absence {
            buffer.set_input_state(fact as u8);
        }
        Some(buffer)
    }

    /// An owner handle that keeps this buffer's allocation alive — the keep-alive a
    /// zero-copy foreign export (Arrow / DLPack) hands the consumer alongside the raw
    /// [`as_ptr`](Self::as_ptr) pointer, so the bytes outlive this `Buffer`. Cloning is
    /// `O(1)` (an `Arc` bump) and exposes no volas-internal type to the export crate.
    /// The export reads the rows this view holds, so they are published: a later
    /// write into them copies first, and appends still land past them in place.
    #[doc(hidden)]
    #[inline]
    pub fn keepalive(&self) -> Arc<dyn Any + Send + Sync> {
        match &self.owner {
            Owner::Shared(alloc) => alloc.keepalive(self.ptr, self.len),
            Owner::Foreign(guard) => guard.clone(),
        }
    }
}

impl Buffer<f64> {
    /// Adopt an admitted result Vec. The shared header is created by the first
    /// clone or export, while writes through the sole owner can use the Vec directly.
    pub(crate) fn from_unique_vec(values: Vec<f64>) -> Self {
        let (ptr, len, owner) = SharedAllocation::take_unique_vec(values);
        Self::with(ptr, len, Owner::Shared(owner), UNKNOWN)
    }
}

impl<T: Element> Drop for Buffer<T> {
    fn drop(&mut self) {
        self.release_unique_storage();
    }
}

impl<T: Element + Clone> Buffer<T> {
    /// Consume into an owned `Vec` — no copy when uniquely owned, else one copy.
    #[doc(hidden)]
    #[inline]
    pub fn into_vec(mut self) -> Vec<T> {
        match self.with_sole_vec(std::mem::take) {
            Some(values) => values,
            None => self.as_slice().to_vec(),
        }
    }

    /// Move a sole buffer into its Vec, or admit and copy a shared buffer.
    #[doc(hidden)]
    pub fn into_vec_in_budget(
        mut self,
        budget: &crate::MemoryBudget,
        role: &'static str,
    ) -> crate::Result<Vec<T>> {
        if let Some(values) = self.with_sole_vec(std::mem::take) {
            return Ok(values);
        }
        let len = self.len();
        let bytes = std::alloc::Layout::array::<T>(len)
            .map_err(|_| crate::materialization::capacity_overflow(role))?
            .size() as u128;
        budget.check_transient(len, bytes, role)?;
        let mut result = Vec::new();
        crate::reserve_row_storage(len, role, |n| result.try_reserve_exact(n))?;
        result.extend_from_slice(self.as_slice());
        Ok(result)
    }
}

/// A float element: one that can be NaN.
pub trait Float: Element + Copy {
    /// Whether this value is NaN.
    fn is_nan_value(self) -> bool;
    /// Whether the cell is not finite.
    fn is_non_finite(self) -> bool;
    /// The computation input fact of this cell.
    fn input_fact(self) -> InputFact;
    /// The shared column input scan.
    fn scan_input(values: &[Self]) -> InputFact;
}

impl Float for f64 {
    #[inline]
    fn is_non_finite(self) -> bool {
        !self.is_finite()
    }
    #[inline]
    fn input_fact(self) -> InputFact {
        InputFact::of(self)
    }
    fn scan_input(values: &[Self]) -> InputFact {
        missing::input_fact(values)
    }
    #[inline]
    fn is_nan_value(self) -> bool {
        self.is_nan()
    }
}

impl Float for f32 {
    #[inline]
    fn is_non_finite(self) -> bool {
        !self.is_finite()
    }
    #[inline]
    fn input_fact(self) -> InputFact {
        if !self.is_finite() {
            InputFact::NonFinite
        } else {
            InputFact::Bounded
        }
    }
    fn scan_input(values: &[Self]) -> InputFact {
        if missing::any_nonfinite_f32(values) {
            InputFact::NonFinite
        } else {
            InputFact::Bounded
        }
    }
    #[inline]
    fn is_nan_value(self) -> bool {
        self.is_nan()
    }
}

#[path = "buffer/capacity.rs"]
mod capacity;

pub(crate) const FLOAT_FACT_BITS: u32 = 5;
pub(crate) const MAX_FACT_VERSION: u64 = u64::MAX >> (VALID_SHIFT + FLOAT_FACT_BITS);
const INPUT_BITS: u64 = 0b00111;
const NAN_BIT: u64 = 0b01000;
const INFINITY_BIT: u64 = 0b10000;

#[derive(Clone, Copy)]
pub(crate) struct ValidFloatFacts(u64);

impl ValidFloatFacts {
    pub(crate) const EMPTY: Self = Self(InputFact::WithinBand as u64);

    fn merge(self, other: Self) -> Self {
        let flags = (self.0 | other.0) & !INPUT_BITS;
        Self(flags | (self.0 & INPUT_BITS).max(other.0 & INPUT_BITS))
    }

    pub(crate) fn has_nan(self) -> bool {
        self.0 & NAN_BIT != 0
    }

    pub(crate) fn float_facts(self) -> missing::FloatFacts {
        missing::FloatFacts {
            has_nan: self.has_nan(),
            has_infinity: self.0 & INFINITY_BIT != 0,
        }
    }

    pub(crate) fn input_fact_with_floor(self) -> InputFact {
        InputFact::from_state((self.0 & INPUT_BITS) as u8).expect("valid float input fact")
    }

    pub(crate) fn input_fact(self) -> InputFact {
        self.input_fact_with_floor().max(InputFact::Bounded)
    }
}

impl<T: Float + Into<f64>> Buffer<T> {
    pub(crate) fn valid_float_facts(&self, valid: &crate::Validity) -> ValidFloatFacts {
        self.known_valid_float_facts(valid).unwrap_or_else(|| {
            let facts = ValidFloatFacts::scan(self, valid, 0);
            self.remember_valid_float_facts(valid, facts);
            facts
        })
    }

    pub(crate) fn known_valid_float_facts(
        &self,
        valid: &crate::Validity,
    ) -> Option<ValidFloatFacts> {
        let state = self.facts.load() >> VALID_SHIFT;
        if state == 0 || Some(state >> FLOAT_FACT_BITS) != valid.fact_version() {
            return None;
        }
        Some(ValidFloatFacts(state & ((1 << FLOAT_FACT_BITS) - 1)))
    }

    pub(crate) fn remember_valid_float_facts(
        &self,
        valid: &crate::Validity,
        facts: ValidFloatFacts,
    ) {
        if self.can_remember_facts() {
            if let Some(version) = valid.fact_version().filter(|&v| v <= MAX_FACT_VERSION) {
                let fields = ((version << FLOAT_FACT_BITS) | facts.0) << VALID_SHIFT;
                self.facts.update(VALID_FIELDS, fields);
            }
        }
    }

    /// Extend an admitted value/validity pair. A known prefix only needs the
    /// appended cells classified, including the first append with a hole.
    pub(crate) fn append_nullable(
        &mut self,
        valid: &mut crate::Validity,
        source: &Self,
        source_valid: &crate::Validity,
        start: usize,
    ) {
        let before = self
            .known_valid_float_facts(valid)
            .or_else(|| self.is_empty().then_some(ValidFloatFacts::EMPTY));
        let rows = start..source.len();
        let added =
            before.map(|_| ValidFloatFacts::scan(&source[rows.clone()], source_valid, start));
        valid.append_from(self.len(), source_valid, rows.clone());
        self.append(&source[rows]);
        if let (Some(before), Some(added)) = (before, added) {
            self.remember_valid_float_facts(valid, before.merge(added));
        }
    }

    pub(crate) fn append_nulls(&mut self, valid: &mut crate::Validity, zero: T, len: usize) {
        let before = self
            .known_valid_float_facts(valid)
            .or_else(|| self.is_empty().then_some(ValidFloatFacts::EMPTY));
        valid.extend_missing(self.len(), len);
        self.append_repeated(zero, len);
        if let Some(before) = before {
            self.remember_valid_float_facts(valid, before);
        }
    }
}

impl<T: Float> Buffer<T> {
    /// The computation input fact. Remember only Rust-owned bytes.
    #[doc(hidden)]
    pub fn input_fact(&self) -> InputFact {
        self.known_input_fact()
            .unwrap_or_else(|| self.learn_input_fact())
    }

    #[cold]
    #[inline(never)]
    fn learn_input_fact(&self) -> InputFact {
        let fact = T::scan_input(self.as_slice());
        if self.can_remember_facts() {
            self.set_input_state(fact as u8);
            // Finiteness proves structural NaN absence. Only a non-finite column
            // may need a structural NaN scan, because it can hold infinities alone.
            if fact != InputFact::NonFinite {
                self.set_nan_state(NO_NAN);
            } else if self.known_has_nan().is_none() {
                self.set_nan_state(if scan_nan(self.as_slice()) {
                    SOME_NAN
                } else {
                    NO_NAN
                });
            }
        }
        fact
    }

    /// The computation input fact without a scan.
    #[doc(hidden)]
    #[inline]
    pub fn known_input_fact(&self) -> Option<InputFact> {
        InputFact::from_state(self.input_state() & !TESTED_FLOOR)
    }

    /// Whether any computation input is non-finite.
    #[doc(hidden)]
    #[inline]
    pub fn has_nonfinite(&self) -> bool {
        self.input_fact() == InputFact::NonFinite
    }

    /// Whether any computation input is non-finite, when known without scanning.
    #[doc(hidden)]
    #[inline]
    pub fn known_has_nonfinite(&self) -> Option<bool> {
        self.known_input_fact()
            .map(|fact| fact == InputFact::NonFinite)
    }

    /// Whether any value is NaN. Scans once, then remembers until the values change —
    /// except for immutable borrowed memory, whose fact is conservatively scanned
    /// on every query rather than remembered.
    #[doc(hidden)]
    pub fn has_nan(&self) -> bool {
        let state = self.nan_state();
        match state {
            NO_NAN => false,
            SOME_NAN => true,
            _ => {
                let found = scan_nan(self.as_slice());
                if self.can_remember_facts() {
                    self.set_nan_state(if found { SOME_NAN } else { NO_NAN });
                }
                found
            }
        }
    }

    /// The NaN fact if it is already known — never scans.
    #[doc(hidden)]
    pub fn known_has_nan(&self) -> Option<bool> {
        match self.nan_state() {
            NO_NAN => Some(false),
            SOME_NAN => Some(true),
            _ => None,
        }
    }

    /// Copy foreign bytes in before a tracked write, learning their NaN fact from the
    /// copy: it is volas's own memory now, so the fact holds until the next write.
    #[inline]
    fn own(&mut self) {
        if self.is_borrowed() {
            self.copy_in();
        }
    }

    #[cold]
    #[inline(never)]
    fn copy_in(&mut self) {
        let owned = self.as_slice().to_vec();
        let fact = T::scan_input(&owned);
        let state = if fact == InputFact::NonFinite && scan_nan(&owned) {
            SOME_NAN
        } else {
            NO_NAN
        };
        self.replace_storage(owned);
        self.set_nan_state(state);
        self.set_input_state(fact as u8);
    }

    /// Append `other`'s values (in place when this view sits at the end of its
    /// allocation with room, else into a copy), keeping the NaN fact in O(`other`): it
    /// holds a NaN once either part does, and is otherwise what it was. (The states are
    /// ordered `UNKNOWN < NO_NAN < SOME_NAN`, so that is one `max`.)
    #[doc(hidden)]
    pub fn append(&mut self, other: &[T]) {
        self.own();
        // One cell — the live bar — is read and written in place; a batch takes the
        // scanners and the block copy. A NaN is a non-finite cell: values scanned
        // finite hold none, so only a non-finite batch is scanned again for it.
        let (input, nan) = match other {
            [cell] => (T::input_fact(*cell), cell.is_nan_value()),
            _ => {
                let fact = T::scan_input(other);
                (fact, fact == InputFact::NonFinite && scan_nan(other))
            }
        };
        let input = self.input_after_append(input);
        let state = self.nan_state().max(if nan { SOME_NAN } else { UNKNOWN });
        self.push_slice(other);
        self.set_nan_state(state);
        self.set_input_state(input);
    }

    /// Append `len` copies of `value`, keeping the NaN fact.
    #[doc(hidden)]
    pub fn append_repeated(&mut self, value: T, len: usize) {
        self.own();
        let input = if len > 0 {
            self.input_after_append(T::input_fact(value))
        } else {
            self.input_state()
        };
        let added = if len > 0 && value.is_nan_value() {
            SOME_NAN
        } else {
            UNKNOWN
        };
        let state = self.nan_state().max(added);
        self.push_repeated(value, len);
        self.set_nan_state(state);
        self.set_input_state(input);
    }

    #[inline]
    fn input_after_append(&self, added: InputFact) -> u8 {
        let before = self.input_state() & !TESTED_FLOOR;
        if before == UNKNOWN && added != InputFact::NonFinite {
            UNKNOWN
        } else {
            before.max(added as u8)
        }
    }

    /// Overwrite the value at `i` (copying first only when another view can read
    /// that row), keeping the NaN fact where one
    /// write decides it: a NaN written means some NaN; a number written over a
    /// NaN-free buffer keeps it NaN-free; overwriting an old NaN may remove the
    /// last one, so only that case forgets a known NaN.
    #[doc(hidden)]
    pub fn set(&mut self, i: usize, value: T) {
        self.scatter(&[i], |_| value);
    }

    /// Overwrite the value at each of `positions` with `value(k)` for the `k`-th of
    /// them (a later repeat of a position wins), in O(`positions`) when no other view
    /// can read the written rows, keeping the NaN fact where the writes decide it, as
    /// [`set`](Self::set) does for one — judged by the values the written positions
    /// hold afterwards, never by a value a later repeat replaced: a written position
    /// left NaN means some NaN; numbers left over a NaN-free buffer keep it NaN-free;
    /// a known NaN is kept unless the writes cover an old NaN and might remove
    /// the last one.
    #[doc(hidden)]
    pub fn scatter(&mut self, positions: &[usize], value: impl Fn(usize) -> T) {
        self.own();
        let before = self.nan_state();
        let input_before = self.input_state() & !TESTED_FLOOR;
        // The rows from the lowest written position on are the ones a write touches.
        let from = positions.iter().copied().min().unwrap_or(self.len);
        let w = self.tail_mut(from);
        // Inspect the old cells before any write: a repeated position may hold a
        // temporary NaN which a later write removes, without touching an old NaN.
        let covered_nan =
            before == SOME_NAN && positions.iter().any(|&p| w[p - from].is_nan_value());
        let covered_nonfinite = input_before == InputFact::NonFinite as u8
            && positions.iter().any(|&p| w[p - from].is_non_finite());
        for (k, &p) in positions.iter().enumerate() {
            w[p - from] = value(k);
        }
        let left_input = positions
            .iter()
            .map(|&p| T::input_fact(w[p - from]))
            .max()
            .unwrap_or(InputFact::Bounded);
        let left_nan = positions.iter().any(|&p| w[p - from].is_nan_value());
        self.set_input_state(if left_input == InputFact::NonFinite {
            left_input as u8
        } else if covered_nonfinite || input_before == UNKNOWN {
            UNKNOWN
        } else {
            input_before.max(left_input as u8)
        });
        self.set_nan_state(if left_nan {
            SOME_NAN
        } else if covered_nan {
            UNKNOWN
        } else {
            before
        });
    }
}

impl<T: Element> Deref for Buffer<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Element + Clone> Clone for Buffer<T> {
    /// Shares the bytes (an `Arc` bump) and carries the NaN fact. The clone is a
    /// second view of the same rows, so they are published before it exists.
    #[inline]
    fn clone(&self) -> Self {
        let owner = match &self.owner {
            Owner::Shared(alloc) => Owner::Shared(alloc.share(self.ptr, self.len)),
            Owner::Foreign(guard) => Owner::Foreign(Arc::clone(guard)),
        };
        Buffer {
            ptr: self.ptr,
            len: self.len,
            owner,
            facts: T::Nan::new(self.facts.load()),
        }
    }
}

impl<T: Element + PartialEq> PartialEq for Buffer<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Element + fmt::Debug> fmt::Debug for Buffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.as_slice().iter()).finish()
    }
}

impl<T: Element> From<Vec<T>> for Buffer<T> {
    #[inline]
    fn from(v: Vec<T>) -> Self {
        Buffer::from_vec(v)
    }
}

impl<T: Element> FromIterator<T> for Buffer<T> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = T>>(values: I) -> Self {
        Buffer::from_vec(values.into_iter().collect())
    }
}

#[cfg(test)]
#[path = "buffer/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "buffer/capacity_tests.rs"]
mod capacity_tests;

#[cfg(test)]
#[path = "buffer/shared_tests.rs"]
mod shared_tests;
