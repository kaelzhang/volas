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
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::Arc;

#[path = "buffer/shared.rs"]
mod shared;
pub(crate) use shared::Appender;
use shared::Allocation;
use crate::missing::{self, InputFact, scan_nan};

#[path = "buffer/input_fact.rs"]
mod input_fact;

/// What keeps a view's bytes alive.
enum Owner<T> {
    /// A volas-owned growable allocation, shared by every view cloned from it.
    Shared(Arc<Allocation<T>>),
    /// The guard of a zero-copy range of foreign or immutable Rust-owned memory.
    Foreign(Arc<dyn Any + Send + Sync>),
}

/// Whether the values hold a NaN: not yet known, known not to, or known to.
const UNKNOWN: u8 = 0;
const NO_NAN: u8 = 1;
const SOME_NAN: u8 = 2;
// Unknown facts over checked immutable Rust-owned ranges may be remembered.
const IMMUTABLE_UNKNOWN: u8 = 5;
// A bounded immutable range was checked for the lower bound and did not meet it.
const TESTED_FLOOR: u8 = 0x80;

/// Where a buffer keeps its NaN fact: an atomic fact for a float element (with an unknown
/// immutable-range marker; a query
/// records it through `&self` on a `Sync` buffer; every thread derives the same value
/// from the same immutable bytes, so `Relaxed` suffices), nothing at all for an
/// element that cannot be NaN.
pub trait NanFact: Send + Sync {
    #[doc(hidden)]
    fn new(state: u8) -> Self;
    #[doc(hidden)]
    fn get(&self) -> u8;
    #[doc(hidden)]
    fn set(&self, state: u8);
}

impl NanFact for () {
    #[inline]
    fn new(_: u8) -> Self {}
    #[inline]
    fn get(&self) -> u8 {
        UNKNOWN
    }
    #[inline]
    fn set(&self, _: u8) {}
}

impl NanFact for AtomicU8 {
    #[inline]
    fn new(state: u8) -> Self {
        AtomicU8::new(state)
    }
    #[inline]
    fn get(&self) -> u8 {
        self.load(Ordering::Relaxed)
    }
    #[inline]
    fn set(&self, state: u8) {
        self.store(state, Ordering::Relaxed);
    }
}

/// A buffer element — plain data — with where its NaN fact lives (see [`NanFact`]).
pub trait Element: Copy {
    #[doc(hidden)]
    type Nan: NanFact;
}

macro_rules! element {
    ($nan:ty: $($t:ty),*) => { $(impl Element for $t { type Nan = $nan; })* };
}
element!(AtomicU8: f64, f32);
element!((): i64, i32, u8, u64, bool);

/// A typed contiguous buffer: a view of a shared volas-owned allocation, or a
/// zero-copy borrow of foreign memory.
pub struct Buffer<T: Element> {
    /// The first value; valid for `len` reads for as long as `owner` lives.
    ptr: NonNull<T>,
    len: usize,
    owner: Owner<T>,
    /// The memoized NaN fact (`UNKNOWN` / `NO_NAN` / `SOME_NAN`) of a float buffer.
    nan: T::Nan,
    input: T::Nan,
    valid_facts: AtomicU64,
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
            nan: T::Nan::new(nan),
            input: T::Nan::new(if nan == IMMUTABLE_UNKNOWN { IMMUTABLE_UNKNOWN } else { UNKNOWN }),
            valid_facts: AtomicU64::new(0),
        }
    }

    /// An owned buffer from a `Vec` (the volas-computed path).
    #[inline]
    pub fn from_vec(v: Vec<T>) -> Self {
        let len = v.len();
        let alloc = Allocation::new(v);
        Buffer::with(alloc.ptr(), len, Owner::Shared(Arc::new(alloc)), UNKNOWN)
    }

    /// An owned buffer from a `Vec` whose values are already known to hold no NaN.
    #[inline]
    pub(crate) fn from_vec_no_nan(v: Vec<T>) -> Self {
        let len = v.len();
        let alloc = Allocation::new(v);
        Buffer::with(alloc.ptr(), len, Owner::Shared(Arc::new(alloc)), NO_NAN)
    }

    /// A zero-copy borrow of foreign memory.
    ///
    /// # Safety
    /// `ptr` must point to `len` initialised, contiguous `T` that stay valid and
    /// immutable for as long as `guard` is alive; `guard` must own that allocation.
    /// The region must be a valid Rust slice, including the `isize::MAX` byte bound.
    #[inline]
    pub unsafe fn from_foreign(
        ptr: NonNull<T>,
        len: usize,
        guard: Arc<dyn Any + Send + Sync>,
    ) -> Self {
        Buffer::with(ptr, len, Owner::Foreign(guard), UNKNOWN)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `from_foreign` or checked `from_shared_range` gives a guard that
        // keeps these `len` initialized, immutable values alive; a shared allocation
        // keeps the rows of every view initialized and unwritten while another view
        // can read them (`buffer/shared.rs`), and this view's own writes need `&mut`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Pointer to the first element (valid for [`len`](Self::len) reads).
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.as_slice().as_ptr()
    }

    /// Whether the bytes are a guarded zero-copy view.
    #[inline]
    pub fn is_borrowed(&self) -> bool {
        matches!(self.owner, Owner::Foreign(_))
    }

    #[inline]
    fn nan_state(&self) -> u8 {
        self.nan.get()
    }

    #[inline]
    fn set_nan_state(&self, state: u8) {
        self.nan.set(state);
    }

    #[inline]
    fn forget_valid_float_facts(&mut self) {
        *self.valid_facts.get_mut() = 0;
    }

    #[inline]
    fn subrange_input_state(&self) -> u8 {
        let state = self.input.get() & !TESTED_FLOOR;
        InputFact::from_state(state).and_then(InputFact::subrange).map_or(UNKNOWN, |fact| fact as u8)
    }
}

impl<T: Element + Send + Sync + 'static> Buffer<T> {
    /// A checked zero-copy range of an immutable Rust-owned allocation. The guard
    /// owns the Vec; any external `Arc::make_mut` copies while this view exists.
    /// These immutable ranges remember their own NaN fact and materialize only their
    /// selected range on a write. Empty ranges are valid; invalid ranges are rejected.
    pub fn from_shared_range(owner: Arc<Vec<T>>, range: std::ops::Range<usize>) -> Option<Self> {
        let values = owner.get(range)?;
        // A slice reference always has a non-null aligned pointer, including when empty.
        let ptr = NonNull::new(values.as_ptr() as *mut T).expect("slice pointer");
        let len = values.len();
        Some(Buffer::with(ptr, len, Owner::Foreign(owner), IMMUTABLE_UNKNOWN))
    }

    /// Carry only absence facts into a copied subrange. A present bad value may be
    /// outside the selected rows, so presence facts remain unknown.
    pub(crate) fn from_shared_known_range(
        owner: Arc<Vec<T>>, range: std::ops::Range<usize>, nan_free: bool, input: Option<InputFact>,
    ) -> Option<Self> {
        let buffer = Self::from_shared_range(owner, range)?;
        let absence = input.and_then(InputFact::subrange);
        if nan_free || absence.is_some() { buffer.set_nan_state(NO_NAN); }
        if let Some(fact) = absence { buffer.input.set(fact as u8); }
        Some(buffer)
    }

    /// An owner handle that keeps this buffer's allocation alive — the keep-alive a
    /// zero-copy foreign export (Arrow / DLPack) hands the consumer alongside the raw
    /// [`as_ptr`](Self::as_ptr) pointer, so the bytes outlive this `Buffer`. Cloning is
    /// `O(1)` (an `Arc` bump) and exposes no volas-internal type to the export crate.
    /// The export reads the rows this view holds, so they are published: a later
    /// write into them copies first, and appends still land past them in place.
    #[inline]
    pub fn keepalive(&self) -> Arc<dyn Any + Send + Sync> {
        match &self.owner {
            Owner::Shared(alloc) => {
                alloc.publish(self.len);
                alloc.clone()
            },
            Owner::Foreign(guard) => guard.clone(),
        }
    }
}

impl<T: Element + Clone> Buffer<T> {
    /// Consume into an owned `Vec` — no copy when uniquely owned, else one copy.
    #[inline]
    pub fn into_vec(mut self) -> Vec<T> {
        match self.with_sole_vec(std::mem::take) {
            Some(values) => values,
            None => self.as_slice().to_vec(),
        }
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
    fn is_non_finite(self) -> bool { !self.is_finite() }
    #[inline]
    fn input_fact(self) -> InputFact { InputFact::of(self) }
    fn scan_input(values: &[Self]) -> InputFact { missing::input_fact(values) }
    #[inline]
    fn is_nan_value(self) -> bool {
        self.is_nan()
    }
}

impl Float for f32 {
    #[inline]
    fn is_non_finite(self) -> bool { !self.is_finite() }
    #[inline]
    fn input_fact(self) -> InputFact {
        if !self.is_finite() { InputFact::NonFinite } else { InputFact::Bounded }
    }
    fn scan_input(values: &[Self]) -> InputFact {
        if missing::any_nonfinite_f32(values) { InputFact::NonFinite } else { InputFact::Bounded }
    }
    #[inline]
    fn is_nan_value(self) -> bool {
        self.is_nan()
    }
}

#[path = "buffer/capacity.rs"]
mod capacity;

pub(crate) const FLOAT_FACT_BITS: u32 = 5;
const INPUT_BITS: u64 = 0b00111;
const NAN_BIT: u64 = 0b01000;
const INFINITY_BIT: u64 = 0b10000;

#[derive(Clone, Copy)]
pub(crate) struct ValidFloatFacts(u64);

impl ValidFloatFacts {
    const EMPTY: Self = Self(InputFact::WithinBand as u64);

    fn scan<T: Float + Into<f64>>(values: &[T], valid: &crate::Validity, start: usize) -> Self {
        let dense = valid.null_count() == 0;
        let mut facts = Self::EMPTY;
        for (offset, &value) in values.iter().enumerate() {
            if dense || valid.is_valid_in_bounds(start + offset) {
                let value = value.into();
                let input = InputFact::of(value);
                let input = if input == InputFact::Bounded
                    && (value == 0.0 || value.abs() >= missing::INPUT_MAGNITUDE_FLOOR)
                {
                    InputFact::WithinBand
                } else {
                    input
                };
                let flags = if value.is_nan() {
                    NAN_BIT
                } else if value.is_infinite() {
                    INFINITY_BIT
                } else {
                    0
                };
                facts = facts.merge(Self(input as u64 | flags));
                if facts.0 == (InputFact::NonFinite as u64 | NAN_BIT | INFINITY_BIT) {
                    break;
                }
            }
        }
        facts
    }

    fn merge(self, other: Self) -> Self {
        let flags = (self.0 | other.0) & !INPUT_BITS;
        Self(flags | (self.0 & INPUT_BITS).max(other.0 & INPUT_BITS))
    }

    pub(crate) fn has_nan(self) -> bool { self.0 & NAN_BIT != 0 }

    pub(crate) fn float_facts(self) -> missing::FloatFacts {
        missing::FloatFacts { has_nan: self.has_nan(), has_infinity: self.0 & INFINITY_BIT != 0 }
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

    pub(crate) fn known_valid_float_facts(&self, valid: &crate::Validity) -> Option<ValidFloatFacts> {
        let state = self.valid_facts.load(Ordering::Relaxed);
        if state == 0 || Some(state >> FLOAT_FACT_BITS) != valid.fact_version() {
            return None;
        }
        Some(ValidFloatFacts(state & ((1 << FLOAT_FACT_BITS) - 1)))
    }

    fn remember_valid_float_facts(&self, valid: &crate::Validity, facts: ValidFloatFacts) {
        if !self.is_borrowed() || self.input.get() == IMMUTABLE_UNKNOWN || self.known_input_fact().is_some() {
            if let Some(version) = valid.fact_version() {
                self.valid_facts.store((version << FLOAT_FACT_BITS) | facts.0, Ordering::Relaxed);
            }
        }
    }

    /// Extend an admitted value/validity pair. A known prefix only needs the
    /// appended cells classified, including the first append with a hole.
    pub(crate) fn append_nullable(
        &mut self, valid: &mut crate::Validity,
        source: &Self, source_valid: &crate::Validity, start: usize,
    ) {
        let before = self.known_valid_float_facts(valid)
            .or_else(|| self.is_empty().then_some(ValidFloatFacts::EMPTY));
        let rows = start..source.len();
        let added = before.map(|_| ValidFloatFacts::scan(&source[rows.clone()], source_valid, start));
        valid.append_from(self.len(), source_valid, rows.clone());
        self.append(&source[rows]);
        if let (Some(before), Some(added)) = (before, added) {
            self.remember_valid_float_facts(valid, before.merge(added));
        }
    }

    pub(crate) fn append_nulls(&mut self, valid: &mut crate::Validity, zero: T, len: usize) {
        let before = self.known_valid_float_facts(valid)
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
    pub fn input_fact(&self) -> InputFact {
        self.known_input_fact().unwrap_or_else(|| self.learn_input_fact())
    }

    #[cold]
    #[inline(never)]
    fn learn_input_fact(&self) -> InputFact {
        let fact = T::scan_input(self.as_slice());
        if self.input.get() == IMMUTABLE_UNKNOWN || !self.is_borrowed() {
            self.input.set(fact as u8);
            // Finiteness proves structural NaN absence. Only a non-finite column
            // may need a structural NaN scan, because it can hold infinities alone.
            if fact != InputFact::NonFinite {
                self.set_nan_state(NO_NAN);
            } else if self.known_has_nan().is_none() {
                self.set_nan_state(if scan_nan(self.as_slice()) { SOME_NAN } else { NO_NAN });
            }
        }
        fact
    }

    /// The computation input fact without a scan.
    #[inline]
    pub fn known_input_fact(&self) -> Option<InputFact> {
        InputFact::from_state(self.input.get() & !TESTED_FLOOR)
    }

    /// Whether any computation input is non-finite.
    #[inline]
    pub fn has_nonfinite(&self) -> bool {
        self.input_fact() == InputFact::NonFinite
    }

    /// Whether any computation input is non-finite, when known without scanning.
    #[inline]
    pub fn known_has_nonfinite(&self) -> Option<bool> {
        self.known_input_fact().map(|fact| fact == InputFact::NonFinite)
    }

    /// Whether any value is NaN. Scans once, then remembers until the values change —
    /// except for immutable borrowed memory, whose fact is conservatively scanned
    /// on every query rather than remembered.
    pub fn has_nan(&self) -> bool {
        let state = self.nan_state();
        match state {
            NO_NAN => false,
            SOME_NAN => true,
            _ => {
                let found = scan_nan(self.as_slice());
                if state == IMMUTABLE_UNKNOWN || !self.is_borrowed() {
                    self.set_nan_state(if found { SOME_NAN } else { NO_NAN });
                }
                found
            }
        }
    }

    /// The NaN fact if it is already known — never scans.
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
        let state = if fact == InputFact::NonFinite && scan_nan(&owned) { SOME_NAN } else { NO_NAN };
        self.replace_storage(owned);
        self.set_nan_state(state);
        self.input.set(fact as u8);
    }

    /// Append `other`'s values (in place when this view sits at the end of its
    /// allocation with room, else into a copy), keeping the NaN fact in O(`other`): it
    /// holds a NaN once either part does, and is otherwise what it was. (The states are
    /// ordered `UNKNOWN < NO_NAN < SOME_NAN`, so that is one `max`.)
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
        self.input.set(input);
    }

    /// Append `len` copies of `value`, keeping the NaN fact.
    pub fn append_repeated(&mut self, value: T, len: usize) {
        self.own();
        let input = if len > 0 { self.input_after_append(T::input_fact(value)) } else { self.input.get() };
        let added = if len > 0 && value.is_nan_value() {
            SOME_NAN
        } else {
            UNKNOWN
        };
        let state = self.nan_state().max(added);
        self.push_repeated(value, len);
        self.set_nan_state(state);
        self.input.set(input);
    }

    #[inline]
    fn input_after_append(&self, added: InputFact) -> u8 {
        let before = self.input.get() & !TESTED_FLOOR;
        if before == UNKNOWN && added != InputFact::NonFinite { UNKNOWN }
        else { before.max(added as u8) }
    }

    /// Overwrite the value at `i` (copying first only when another view can read
    /// that row), keeping the NaN fact where one
    /// write decides it: a NaN written means some NaN; a number written over a
    /// NaN-free buffer keeps it NaN-free; overwriting an old NaN may remove the
    /// last one, so only that case forgets a known NaN.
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
    pub fn scatter(&mut self, positions: &[usize], value: impl Fn(usize) -> T) {
        self.own();
        let before = self.nan_state();
        let input_before = self.input.get() & !TESTED_FLOOR;
        // The rows from the lowest written position on are the ones a write touches.
        let from = positions.iter().copied().min().unwrap_or(self.len);
        let w = self.tail_mut(from);
        // Inspect the old cells before any write: a repeated position may hold a
        // temporary NaN which a later write removes, without touching an old NaN.
        let covered_nan = before == SOME_NAN
            && positions.iter().any(|&p| w[p - from].is_nan_value());
        let covered_nonfinite = input_before == InputFact::NonFinite as u8
            && positions.iter().any(|&p| w[p - from].is_non_finite());
        for (k, &p) in positions.iter().enumerate() {
            w[p - from] = value(k);
        }
        let left_input = positions.iter().map(|&p| T::input_fact(w[p - from])).max().unwrap_or(InputFact::Bounded);
        let left_nan = positions.iter().any(|&p| w[p - from].is_nan_value());
        self.input.set(if left_input == InputFact::NonFinite { left_input as u8 }
            else if covered_nonfinite || input_before == UNKNOWN { UNKNOWN }
            else { input_before.max(left_input as u8) });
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
            Owner::Shared(alloc) => {
                alloc.publish(self.len);
                Owner::Shared(Arc::clone(alloc))
            },
            Owner::Foreign(guard) => Owner::Foreign(Arc::clone(guard)),
        };
        let mut out = Buffer::with(self.ptr, self.len, owner, self.nan_state());
        out.input.set(self.input.get());
        *out.valid_facts.get_mut() = self.valid_facts.load(Ordering::Relaxed);
        out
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
mod tests {
    use super::*;

    #[test]
    fn copied_ranges_preserve_absence_facts_and_forget_presence() {
        let owner = Arc::new(vec![1.0, f64::INFINITY, 3.0]);
        let structural = Buffer::from_shared_known_range(Arc::clone(&owner), 0..3, true, None).unwrap();
        assert_eq!(structural.known_has_nan(), Some(false));
        assert_eq!(structural.known_has_nonfinite(), None);
        assert!(structural.has_nonfinite());
        let mut clean = Buffer::from_shared_known_range(Arc::clone(&owner), 2..3, true, Some(InputFact::Bounded)).unwrap();
        assert_eq!(clean.known_has_nonfinite(), Some(false));
        clean.set(0, f64::NEG_INFINITY);
        assert_eq!(clean.known_has_nonfinite(), Some(true));
        assert_eq!(owner[2], 3.0);
        let selected = structural.slice(2, 3).unwrap();
        assert_eq!(selected.known_has_nonfinite(), None);
        assert!(!selected.has_nonfinite());
        assert!(Buffer::from_shared_known_range(owner, 0..4, false, None).is_none());
    }

    #[test]
    fn immutable_and_foreign_ranges_keep_distinct_computation_facts() {
        let mut foreign = borrowed(vec![1.0, f64::INFINITY]);
        assert!(foreign.has_nonfinite());
        assert_eq!(foreign.known_has_nonfinite(), None);
        assert_eq!(foreign.clone().known_has_nonfinite(), None);
        foreign.set(1, 2.0);
        assert!(!foreign.has_nonfinite());
        assert_eq!(foreign.known_has_nonfinite(), Some(false));
        let owner = Arc::new(vec![1.0, f64::NEG_INFINITY, 3.0]);
        let clean = Buffer::from_shared_range(owner.clone(), 2..3).unwrap();
        assert!(!clean.has_nonfinite());
        assert_eq!(clean.known_has_nonfinite(), Some(false));
        let dirty = Buffer::from_shared_range(owner, 0..3).unwrap();
        assert!(dirty.has_nonfinite());
        assert_eq!(dirty.known_has_nonfinite(), Some(true));
        assert_eq!(dirty.slice(2, 3).unwrap().known_has_nonfinite(), None);
        assert!(!dirty.has_nan());
    }

    #[test]
    fn computation_facts_follow_every_write_and_leave_nan_validity_alone() {
        let mut b = Buffer::from_vec(vec![1.0, 2.0, 3.0]);
        assert_eq!(b.known_has_nonfinite(), None);
        assert!(!b.has_nonfinite());
        assert_eq!(b.known_has_nonfinite(), Some(false));
        b.append(&[f64::INFINITY]);
        assert!(b.has_nonfinite());
        assert!(!b.has_nan());
        b.set(3, 4.0);
        assert_eq!(b.known_has_nonfinite(), None);
        assert!(!b.has_nonfinite());
        let clean = b.clone();
        b.scatter(&[1, 1], |i| if i == 0 { f64::NEG_INFINITY } else { 2.0 });
        assert_eq!(b.known_has_nonfinite(), Some(false));
        b.append_repeated(f64::NEG_INFINITY, 2);
        assert!(b.has_nonfinite());
        assert_eq!(clean.known_has_nonfinite(), Some(false));
        assert_eq!(clean.slice(0, 2).unwrap().known_has_nonfinite(), Some(false));
        b.truncate(4);
        assert_eq!(b.known_has_nonfinite(), None);
        assert!(!b.has_nonfinite());
        let mut f = Buffer::from_vec(vec![1.0f32]);
        assert!(!f.has_nonfinite());
        f.set(0, f32::INFINITY);
        assert!(f.has_nonfinite());
        assert!(!f.has_nan());
    }

    #[test]
    fn shared_ranges_keep_only_their_values_independent_of_owner_writes() {
        let mut owner = Arc::new(vec![9.0, 1.0, 2.0, 8.0]);
        let mut range = Buffer::from_shared_range(Arc::clone(&owner), 1..3).unwrap();
        let old = Arc::downgrade(&owner);
        Arc::make_mut(&mut owner)[1] = 7.0;
        assert_eq!(range.as_slice(), &[1.0, 2.0]);
        assert!(!range.has_nan());
        assert_eq!(range.known_has_nan(), Some(false));
        range.set(0, 3.0);
        assert!(!range.is_borrowed());
        assert_eq!(range.as_slice(), &[3.0, 2.0]);
        assert_eq!(owner.as_slice(), &[9.0, 7.0, 2.0, 8.0]);
        assert!(old.upgrade().is_none());
    }

    #[test]
    fn shared_ranges_validate_bounds_and_keep_exports_alive() {
        let owner = Arc::new(vec![1.0, f64::NAN]);
        assert!(Buffer::from_shared_range(Arc::clone(&owner), 2..2).unwrap().is_empty());
        assert!(Buffer::from_shared_range(Arc::clone(&owner), 2..3).is_none());
        let reversed = std::ops::Range { start: 1, end: 0 };
        assert!(Buffer::from_shared_range(Arc::clone(&owner), reversed).is_none());
        let range = Buffer::from_shared_range(Arc::clone(&owner), 1..2).unwrap();
        assert!(range.has_nan());
        assert_eq!(range.known_has_nan(), Some(true));
        let weak = Arc::downgrade(&owner);
        let export = range.keepalive();
        drop(owner);
        drop(range);
        assert!(weak.upgrade().unwrap()[1].is_nan());
        drop(export);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn shared_range_nan_facts_describe_only_the_selected_range() {
        let owner = Arc::new(vec![f64::NAN, 1.0, 2.0]);
        let missing = Buffer::from_shared_range(Arc::clone(&owner), 0..1).unwrap();
        let clean = Buffer::from_shared_range(Arc::clone(&owner), 1..3).unwrap();
        assert_eq!(missing.known_has_nan(), None);
        assert_eq!(clean.known_has_nan(), None);
        assert!(missing.has_nan());
        assert!(!clean.has_nan());
        assert_eq!(missing.clone().known_has_nan(), Some(true));
        assert_eq!(clean.clone().known_has_nan(), Some(false));
        let known = Buffer::from_shared_known_range(owner, 1..2, true, None).unwrap();
        assert_eq!(known.known_has_nan(), Some(false));
    }

    /// A `Borrowed` buffer that points into `v`'s data, with `v` (as an `Arc`) as
    /// the guard keeping it alive — the shape an Arrow import produces.
    pub(super) fn borrowed(v: Vec<f64>) -> Buffer<f64> {
        let arc = Arc::new(v);
        let ptr = NonNull::new(arc.as_slice().as_ptr() as *mut f64).unwrap();
        let len = arc.len();
        // SAFETY: `arc` owns the `len` f64 and is moved in as the guard.
        unsafe { Buffer::from_foreign(ptr, len, arc) }
    }

    #[test]
    fn owned_basics() {
        let b = Buffer::from_vec(vec![1.0, 2.0, 3.0]);
        assert_eq!(b.len(), 3);
        assert!(!b.is_empty());
        assert_eq!(b.as_slice(), &[1.0, 2.0, 3.0]);
        assert_eq!(&*b, &[1.0, 2.0, 3.0]); // Deref
        assert!(Buffer::<f64>::from_vec(vec![]).is_empty());
        assert_eq!(Buffer::from(vec![1.0]).into_vec(), vec![1.0]); // From + into_vec (no copy)
        assert_eq!(format!("{:?}", b), "[1.0, 2.0, 3.0]"); // Debug
        assert_eq!(b, b.clone()); // Clone + PartialEq (Owned)
    }

    #[test]
    fn borrowed_reads_zero_copy() {
        let b = borrowed(vec![1.0, 2.0, 3.0]);
        assert_eq!(b.len(), 3);
        assert!(!b.is_empty());
        assert_eq!(b.as_slice(), &[1.0, 2.0, 3.0]);
        let c = b.clone(); // Clone (Borrowed): shares the guard, no copy
        assert!(c.is_borrowed());
        assert_eq!(c.as_slice(), &[1.0, 2.0, 3.0]);
        assert_eq!(b, c); // PartialEq across two borrowed views
        assert_eq!(format!("{:?}", b), "[1.0, 2.0, 3.0]");
    }

    #[test]
    fn borrowed_write_materialises_cow() {
        let mut b = borrowed(vec![1.0, 2.0]);
        assert!(b.is_borrowed());
        b.extend_from_slice(&[3.0]); // copy-on-write: becomes Owned
        assert!(!b.is_borrowed());
        assert_eq!(b.as_slice(), &[1.0, 2.0, 3.0]);
        // an owned buffer grows in place
        let at = b.as_ptr();
        b.extend_from_slice(&[4.0]);
        assert_eq!((b.as_slice(), b.as_ptr()), (&[1.0, 2.0, 3.0, 4.0][..], at));
        let mut w = borrowed(vec![1.0, 2.0]);
        w.tail_mut(1)[0] = 5.0; // a write copies foreign bytes too
        assert!(!w.is_borrowed());
        assert_eq!(w.as_slice(), &[1.0, 5.0]);
    }

    #[test]
    fn borrowed_into_vec_copies() {
        assert_eq!(borrowed(vec![7.0, 8.0]).into_vec(), vec![7.0, 8.0]);
        // owned-but-shared into_vec clones (try_unwrap fails)
        let a = Buffer::from_vec(vec![5.0]);
        let _alias = a.clone();
        assert_eq!(a.into_vec(), vec![5.0]);
    }

    // --- the NaN fact: a stale `false` would hide a missing row, so every write
    // --- path must leave it either right or unknown.

    const NAN: f64 = f64::NAN;

    #[test]
    fn the_nan_fact_is_computed_once_and_remembered() {
        let b = Buffer::from_vec(vec![1.0; 20]);
        assert_eq!(b.known_has_nan(), None);
        assert!(!b.has_nan());
        assert_eq!(b.known_has_nan(), Some(false));
        let mut v = vec![1.0; 20];
        v[17] = NAN;
        let c = Buffer::from_vec(v);
        assert!(c.has_nan());
        assert_eq!(c.known_has_nan(), Some(true));
        assert!(c.has_nan()); // remembered
        assert!(borrowed(vec![1.0, NAN]).has_nan());
        assert!(!Buffer::from_vec(vec![f32::INFINITY]).has_nan()); // structural NaN validity keeps IEEE infinity
        assert!(Buffer::from_vec(vec![f32::NAN]).has_nan());
    }

    /// Borrowed bytes conservatively never memoize the NaN fact —
    /// and once copied in by a write, the owned copy may remember again.
    #[test]
    fn a_borrowed_buffer_never_remembers() {
        let arc = Arc::new(vec![NAN, 2.0]);
        let ptr = NonNull::new(arc.as_ptr() as *mut f64).unwrap();
        // SAFETY: `arc` owns the 2 f64 and is the guard.
        let b = unsafe { Buffer::from_foreign(ptr, 2, arc.clone()) };
        assert!(b.has_nan());
        assert_eq!(b.known_has_nan(), None);
        assert!(b.has_nan());
        assert_eq!(b.clone().known_has_nan(), None);
        assert_eq!(b.slice(1, 2).unwrap().known_has_nan(), None);
        let mut owned = b.clone();
        owned.append(&[3.0]); // copied in: owned now, its fact taken from the copy
        assert!(!owned.is_borrowed());
        assert_eq!(owned.known_has_nan(), Some(true));
    }

    /// A tracked write copies foreign bytes in and learns their fact from the copy —
    /// volas's own memory now — so an imported column appended live gets the clean
    /// fast path.
    #[test]
    fn a_tracked_write_learns_the_fact_of_the_foreign_bytes_it_copies() {
        let mut a = borrowed(vec![1.0, 2.0]);
        a.append(&[3.0]);
        assert_eq!(a.known_has_nan(), Some(false));
        let mut r = borrowed(vec![1.0]);
        r.append_repeated(2.0, 2);
        assert_eq!(r.known_has_nan(), Some(false));
        let mut s = borrowed(vec![1.0, 2.0]);
        s.set(0, 5.0);
        assert_eq!(s.known_has_nan(), Some(false));
        let mut n = borrowed(vec![NAN, 2.0]);
        n.set(0, 5.0); // the copy held the NaN being overwritten: forget it
        assert_eq!(n.known_has_nan(), None);
        assert!(!n.has_nan());
        let mut m = borrowed(vec![NAN]);
        m.append(&[1.0]);
        assert_eq!(m.known_has_nan(), Some(true));
    }

    #[test]
    fn an_untracked_write_forgets_the_fact() {
        let mut b = Buffer::from_vec(vec![1.0, 2.0]);
        assert!(!b.has_nan());
        b.tail_mut(0)[0] = NAN;
        assert_eq!(b.known_has_nan(), None);
        assert!(b.has_nan());
        // copy-on-write of a borrowed buffer, too
        let mut f = borrowed(vec![1.0]);
        assert!(!f.has_nan());
        f.extend_from_slice(&[NAN]);
        assert!(f.has_nan());
        let mut r = Buffer::from_vec(vec![1.0]);
        assert!(!r.has_nan());
        r.extend_repeated(NAN, 2);
        assert_eq!(r.known_has_nan(), None);
        assert!(r.has_nan());
        let mut w = Buffer::from_vec(vec![1.0, 2.0, 3.0]);
        assert!(!w.has_nan());
        w.write_at(&[2, 1, 2], |k| [7.0, NAN, 9.0][k]); // a later repeat wins
        assert_eq!(w.known_has_nan(), None);
        assert_eq!(w.as_slice()[2], 9.0);
        assert!(w.has_nan());
    }

    #[test]
    fn a_clone_carries_the_fact_and_a_write_to_one_side_does_not_leak() {
        let a = Buffer::from_vec(vec![1.0, 2.0]);
        assert!(!a.has_nan());
        let mut b = a.clone();
        assert_eq!(b.known_has_nan(), Some(false));
        b.set(0, NAN); // copy-on-write: `a` keeps its bytes and its fact
        assert!(b.has_nan());
        assert!(!a.has_nan());
        assert_eq!(a.as_slice(), &[1.0, 2.0]);
    }

    #[test]
    fn append_keeps_the_fact() {
        let mut b = Buffer::from_vec(vec![1.0]);
        b.append(&[2.0]);
        assert_eq!(b.known_has_nan(), None); // unknown stays unknown without a NaN
        assert!(!b.has_nan());
        b.append(&[3.0, 4.0]);
        assert_eq!(b.known_has_nan(), Some(false));
        b.append(&[NAN]);
        assert_eq!(b.known_has_nan(), Some(true));
        b.append(&[5.0]);
        assert_eq!(b.known_has_nan(), Some(true));
        let mut u = Buffer::from_vec(vec![1.0]);
        u.append(&[NAN]);
        assert_eq!(u.known_has_nan(), Some(true));
    }

    #[test]
    fn append_repeated_keeps_the_fact() {
        let mut b = Buffer::from_vec(vec![1.0]);
        assert!(!b.has_nan());
        b.append_repeated(2.0, 3);
        assert_eq!(b.known_has_nan(), Some(false));
        b.append_repeated(NAN, 0);
        assert_eq!(b.known_has_nan(), Some(false));
        b.append_repeated(NAN, 2);
        assert_eq!(b.known_has_nan(), Some(true));
        let mut u = Buffer::from_vec(vec![1.0]);
        u.append_repeated(2.0, 1);
        assert_eq!(u.known_has_nan(), None);
        let mut s = Buffer::from_vec(vec![NAN]);
        assert!(s.has_nan());
        s.append_repeated(1.0, 1);
        assert_eq!(s.known_has_nan(), Some(true));
    }

    #[test]
    fn set_keeps_the_fact_where_one_write_decides_it() {
        let mut b = Buffer::from_vec(vec![1.0, 2.0]);
        assert!(!b.has_nan());
        b.set(1, 3.0);
        assert_eq!(b.known_has_nan(), Some(false));
        b.set(0, NAN);
        assert_eq!(b.known_has_nan(), Some(true));
        b.set(0, 1.0); // the only NaN may be gone: forget, never claim either way
        assert_eq!(b.known_has_nan(), None);
        assert!(!b.has_nan());
        let mut u = Buffer::from_vec(vec![NAN, 1.0]);
        u.set(1, 2.0); // unknown stays unknown
        assert_eq!(u.known_has_nan(), None);
        assert!(u.has_nan());
    }

    #[test]
    fn scatter_writes_many_cells_in_place_keeping_the_fact() {
        let mut b = Buffer::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        assert!(!b.has_nan());
        let at = b.as_ptr();
        b.scatter(&[3, 0, 3], |k| [7.0, 8.0, 9.0][k]); // a later repeat wins
        assert_eq!((b.as_slice(), b.as_ptr()), (&[8.0, 2.0, 3.0, 9.0][..], at));
        assert_eq!(b.known_has_nan(), Some(false));
        b.scatter(&[1, 2], |k| if k == 0 { NAN } else { 0.0 });
        assert_eq!(b.known_has_nan(), Some(true));
        b.scatter(&[1], |_| 1.0); // the only NaN may be gone: forget
        assert_eq!(b.known_has_nan(), None);
        let mut f = borrowed(vec![1.0, NAN]); // foreign bytes are copied in first
        f.scatter(&[0], |_| 5.0);
        assert!(!f.is_borrowed());
        assert_eq!(f.known_has_nan(), Some(true));
        assert!(f.has_nan());
    }

    #[test]
    fn scatter_judges_the_fact_by_the_values_a_repeated_position_keeps() {
        // a NaN written and then overwritten at the same position leaves no NaN
        let mut b = Buffer::from_vec(vec![1.0, 2.0, 3.0]);
        assert!(!b.has_nan());
        b.scatter(&[1, 1], |k| [NAN, 5.0][k]);
        assert_eq!(b.as_slice(), &[1.0, 5.0, 3.0]);
        assert_eq!(b.known_has_nan(), Some(false));
        // the other order keeps the NaN
        b.scatter(&[2, 2], |k| [6.0, NAN][k]);
        assert_eq!(b.known_has_nan(), Some(true));
        // over a buffer holding a NaN, numbers written may have removed the last one
        b.scatter(&[2, 0, 2], |k| [NAN, 7.0, 8.0][k]);
        assert_eq!(b.known_has_nan(), None);
        assert!(!b.has_nan());
    }

    #[test]
    fn a_slice_of_a_nan_free_buffer_is_nan_free() {
        let b = Buffer::from_vec(vec![1.0, 2.0, 3.0]);
        assert_eq!(b.slice(0, 2).unwrap().known_has_nan(), None);
        assert!(!b.has_nan());
        let s = b.slice(1, 3).unwrap();
        assert_eq!(s.as_slice(), &[2.0, 3.0]);
        assert_eq!(s.known_has_nan(), Some(false));
        let n = Buffer::from_vec(vec![NAN, 1.0]);
        assert!(n.has_nan());
        let t = n.slice(1, 2).unwrap(); // the NaN may be outside the slice
        assert_eq!(t.known_has_nan(), None);
        assert!(!t.has_nan());
    }
}

#[cfg(test)]
#[path = "buffer/capacity_tests.rs"]
mod capacity_tests;

#[cfg(test)]
#[path = "buffer/shared_tests.rs"]
mod shared_tests;
