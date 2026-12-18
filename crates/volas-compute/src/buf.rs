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
//! [`build_f64`] gets the single-write speed back without the hazard. It hands the
//! caller `n` uninitialized slots as `&mut [MaybeUninit<f64>]` (so the type system
//! forces an explicit `.write()` per slot) and `set_len`s only after the closure
//! returns. In debug / test builds it first poisons every slot and then asserts
//! none survived, so a future code path that forgets a slot aborts the test
//! deterministically — regardless of what the allocator happened to hand out.
//! Release builds compile the poison + assert away (`debug_assertions` off), so the
//! generated code is identical to the retired `set_len` pattern (proven by a
//! release disassembly: same instruction count, the only delta being where the
//! length store lands).
//!
//! Pair this with `MallocPreScribble=1` (macOS) / `MALLOC_PERTURB_` (glibc) when
//! running the suite, and `cargo miri test` in CI, for three independent,
//! luck-free guards against an unwritten slot.

use volas_core::materialization::{AdmittedVec, AdmittedWorkspace, capacity_overflow, reservation_error};
use volas_core::{Buffer, Column, Result, Validity, VolasError};
use volas_numeric::{SpillBudget, window::WideWindowError};

/// Allocate a `VecDeque<T>` with exact admitted capacity and its paired [`AllocationOwner`].
pub(crate) fn alloc_deque<T>(
    count: usize,
    workspace: &AdmittedWorkspace,
) -> Result<(std::collections::VecDeque<T>, volas_core::materialization::AllocationOwner)> {
    let exact_bytes = std::alloc::Layout::array::<T>(count)
        .map_err(|_| capacity_overflow("window entries"))?
        .size() as u128;
    let reservation = workspace.reserve(count, exact_bytes)?;
    let mut deque = std::collections::VecDeque::new();
    deque
        .try_reserve_exact(count)
        .map_err(|_| reservation_error(count, "window entries"))?;
    let actual = std::alloc::Layout::array::<T>(deque.capacity())
        .map_err(|_| capacity_overflow("window entries"))?
        .size() as u128;
    let owner = reservation.into_owner(actual)?;
    Ok((deque, owner))
}

/// Allocate an `AdmittedVec<f64>` of `len` elements filled with `fill`.
#[inline]
pub(crate) fn alloc_filled(
    workspace: &AdmittedWorkspace,
    len: usize,
    fill: f64,
) -> Result<AdmittedVec<f64>> {
    let mut values = workspace.vec(len)?;
    for _ in 0..len {
        values.try_push(fill, workspace)?;
    }
    Ok(values)
}

/// Allocate a `Vec<f64>` of `len` elements filled with `fill`, keeping its owner paired.
#[inline]
pub(crate) fn alloc_filled_vec(
    workspace: &AdmittedWorkspace,
    len: usize,
    fill: f64,
) -> Result<(Vec<f64>, volas_core::materialization::AllocationOwner)> {
    Ok(alloc_filled(workspace, len, fill)?.into_parts())
}

/// Admit and construct `N` compact `SlidingWideSum` rings under `spill`.
pub(crate) fn admit_wide_rings<'a, const N: usize>(
    period: usize,
    spill: &'a SpillBudget,
    workspace: &AdmittedWorkspace,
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
            .map_err(|err| wide_window_error(workspace, role, err))?;
        *ring = Some(next);
    }
    Ok(rings.map(|ring| ring.expect("initialized ring")))
}

pub(crate) static INLINE_SPILL: SpillBudget = SpillBudget::new(0);

/// Lazily attach a workspace-backed spill budget on first wide recovery.
pub(crate) fn lazy_spill<'a>(
    slot: &'a std::cell::OnceCell<Result<SpillBudget>>,
    workspace: &AdmittedWorkspace,
) -> Result<&'a SpillBudget> {
    slot.get_or_init(|| workspace.admit_wide_spill())
        .as_ref()
        .map_err(Clone::clone)
}

/// Map a [`WideWindowError`] failure to a [`VolasError`], reporting the
/// workspace's real parent budget cap and cap source on spill exhaustion.
#[cold]
#[inline(never)]
pub(crate) fn wide_window_error(
    workspace: &AdmittedWorkspace,
    role: &str,
    err: WideWindowError,
) -> VolasError {
    match err {
        WideWindowError::Memory => workspace.over_budget_for_spill(role),
        WideWindowError::Invalid => VolasError::Value(format!("invalid {role} window")),
        WideWindowError::Capacity => capacity_overflow(role),
        WideWindowError::Allocation(count) => reservation_error(count, role),
    }
}

/// Funded validity bitmap builder backed by `AdmittedVec<u64>`, allocated
/// lazily only when a missing row appears after a valid row.
pub(crate) struct AdmittedValidity<'a> {
    workspace: &'a AdmittedWorkspace,
    total_len: usize,
    words: Option<AdmittedVec<u64>>,
    len: usize,
    prefix_missing: usize,
    saw_valid: bool,
    error: Option<VolasError>,
}

impl<'a> AdmittedValidity<'a> {
    pub(crate) fn new(len: usize, workspace: &'a AdmittedWorkspace) -> Result<Self> {
        Ok(Self {
            workspace,
            total_len: len,
            words: None,
            len: 0,
            prefix_missing: 0,
            saw_valid: false,
            error: None,
        })
    }

    #[inline]
    pub(crate) fn push(&mut self, valid: bool) {
        if self.error.is_some() {
            return;
        }
        let idx = self.len;
        if let Some(words) = &mut self.words {
            if valid {
                words.as_mut_slice()[idx / 64] |= 1u64 << (idx % 64);
            }
            self.len = idx + 1;
            return;
        }
        if valid {
            self.saw_valid = true;
            self.len = idx + 1;
        } else if !self.saw_valid {
            self.prefix_missing += 1;
            self.len = idx + 1;
        } else {
            let word_count = self.total_len.max(idx + 1).div_ceil(64);
            let mut words = match self.workspace.vec(word_count) {
                Ok(words) => words,
                Err(err) => {
                    self.error = Some(err);
                    return;
                }
            };
            for _ in 0..word_count {
                if let Err(err) = words.try_push(0, self.workspace) {
                    self.error = Some(err);
                    return;
                }
            }
            let slice = words.as_mut_slice();
            for row in self.prefix_missing..idx {
                slice[row / 64] |= 1u64 << (row % 64);
            }
            self.words = Some(words);
            self.len = idx + 1;
        }
    }

    pub(crate) fn finish(self, workspace: &AdmittedWorkspace) -> Result<Validity> {
        if let Some(err) = self.error {
            return Err(err);
        }
        match self.words {
            None if self.prefix_missing == 0 => Ok(Validity::dense()),
            None => Ok(Validity::missing_prefix(self.len, self.prefix_missing)),
            Some(words) => Validity::from_admitted_words(words, self.len, workspace),
        }
    }
}

pub(crate) fn missing_prefix_validity(
    len: usize,
    missing: usize,
    _workspace: &AdmittedWorkspace,
) -> Result<Validity> {
    Ok(Validity::missing_prefix(len, missing))
}

pub(crate) fn f64_column_from_admitted(
    values: AdmittedVec<f64>,
    validity: Validity,
    workspace: &AdmittedWorkspace,
) -> Result<Column> {
    let buffer = Buffer::from_admitted(values, workspace)?;
    Column::from_f64_buffer(buffer, validity)
}

pub(crate) fn bool_column_from_admitted(
    values: AdmittedVec<bool>,
    validity: Validity,
    workspace: &AdmittedWorkspace,
) -> Result<Column> {
    let buffer = Buffer::from_admitted(values, workspace)?;
    Column::from_bool_buffer(buffer, validity)
}

/// Contiguous f64 slice either borrowed from a column or materialized into an admitted buffer.
pub(crate) enum ContiguousSlice<'a> {
    Borrowed(&'a [f64]),
    Owned(AdmittedVec<f64>),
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

pub(crate) fn contiguous_input<'a>(
    input: &'a Column,
    workspace: &AdmittedWorkspace,
) -> Result<ContiguousSlice<'a>> {
    if let Some(data) = input.as_f64() {
        return Ok(ContiguousSlice::Borrowed(data));
    }
    let mut data = workspace.vec(input.len())?;
    for row in 0..input.len() {
        data.try_push(input.get_f64(row), workspace)?;
    }
    Ok(ContiguousSlice::Owned(data))
}

fn stage_into<'a>(
    inputs: &[&'a Column],
    staged: &mut [ContiguousSlice<'a>],
    workspace: &AdmittedWorkspace,
) -> Result<()> {
    for (destination, input) in staged.iter_mut().zip(inputs) {
        *destination = contiguous_input(input, workspace)?;
    }
    Ok(())
}

pub(crate) fn stage_contiguous_inputs<'a, const N: usize>(
    inputs: [&'a Column; N],
    workspace: &AdmittedWorkspace,
) -> Result<[ContiguousSlice<'a>; N]> {
    let mut staged: [ContiguousSlice<'a>; N] =
        std::array::from_fn(|_| ContiguousSlice::Borrowed(&[]));
    stage_into(&inputs, &mut staged, workspace)?;
    Ok(staged)
}

pub(crate) fn stage_contiguous_slice<'a>(
    inputs: &[&'a Column],
    workspace: &AdmittedWorkspace,
) -> Result<[ContiguousSlice<'a>; 8]> {
    let mut staged: [ContiguousSlice<'a>; 8] =
        std::array::from_fn(|_| ContiguousSlice::Borrowed(&[]));
    stage_into(inputs, &mut staged, workspace)?;
    Ok(staged)
}

/// Copy a plain `Vec<f64>` produced by a raw kernel into a budget-admitted vector.
pub(crate) fn admit_f64_vec(
    values: Vec<f64>,
    workspace: &AdmittedWorkspace,
) -> Result<AdmittedVec<f64>> {
    let mut out = workspace.vec(values.len())?;
    out.try_extend_from_slice(&values, workspace)?;
    Ok(out)
}

/// Publish a contiguous batch kernel whose result is allocated in `AdmittedVec<f64>`.
pub(crate) fn dense_batch_output(
    rows: usize,
    lookback: usize,
    budget: &mut volas_core::MemoryBudget,
    calculate: impl FnOnce(&AdmittedWorkspace) -> Result<AdmittedVec<f64>>,
) -> Result<Column> {
    try_dense_batch_output(rows, lookback, budget, |workspace| {
        calculate(workspace).map(Some)
    })
    .map(|column| column.expect("the batch calculation provides its output"))
}

/// Release the output reservation if a value-only kernel needs recovery.
pub(crate) fn try_dense_batch_output(
    rows: usize,
    lookback: usize,
    budget: &mut volas_core::MemoryBudget,
    calculate: impl FnOnce(&AdmittedWorkspace) -> Result<Option<AdmittedVec<f64>>>,
) -> Result<Option<Column>> {
    let scope = budget.scope();
    let workspace = scope.workspace("contiguous indicator column bytes");
    let missing = lookback.min(rows);
    let mut values = if rows <= lookback {
        let mut v = workspace.vec(rows)?;
        for _ in 0..rows {
            v.try_push(0.0, &workspace)?;
        }
        v
    } else {
        let Some(values) = calculate(&workspace)? else {
            return Ok(None);
        };
        if values.len() != rows {
            return Err(VolasError::Value("incomplete contiguous indicator output".into()));
        }
        values
    };
    values.as_mut_slice()[..missing].fill(0.0);
    let validity = missing_prefix_validity(rows, missing, &workspace)?;
    let column = f64_column_from_admitted(values, validity, &workspace)?;
    scope.commit();
    Ok(Some(column))
}

/// A NaN with a recognisable payload — never a legitimate indicator value (warm-up
/// is the canonical `f64::NAN`, `0x7ff8_0000_0000_0000`; outputs are finite or that
/// NaN), so a surviving poison slot is unambiguously an unwritten one.
#[cfg(debug_assertions)]
const POISON: f64 = f64::from_bits(0x7ff8_0000_dead_beef);

/// A single-write output buffer with `vec![f64::NAN; n]`-style ergonomics — for the
/// many kernels whose loop already writes `out[i]` (or walks a raw pointer) and would
/// otherwise need re-indenting into [`build_f64`]'s closure. `[0, warm)` is NaN; the
/// valid region `[warm, n)` is written once each via [`OutBuf::set`] (or via the raw
/// [`OutBuf::ptr`]), then [`OutBuf::finish`] yields the column.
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
    use std::mem::MaybeUninit;

    fn build_f64(n: usize, fill: impl FnOnce(&mut [MaybeUninit<f64>])) -> Vec<f64> {
        let mut v = Vec::<f64>::with_capacity(n);
        {
            let slots = &mut v.spare_capacity_mut()[..n];
            #[cfg(debug_assertions)]
            for s in slots.iter_mut() {
                s.write(POISON);
            }
            fill(slots);
            #[cfg(debug_assertions)]
            for (i, s) in slots.iter().enumerate() {
                // SAFETY: every slot was poisoned before `fill`, so it is initialized for read-back.
                let bits = unsafe { s.assume_init() }.to_bits();
                assert!(
                    bits != POISON.to_bits(),
                    "indicator output slot {i} of {n} left unwritten (build_f64 contract)"
                );
            }
        }
        // SAFETY: `fill` initialized all `n <= v.capacity()` slots (checked above in debug).
        unsafe {
            v.set_len(n);
        }
        v
    }

    impl OutBuf {
        fn warmup(n: usize, warm: usize) -> Self {
            Self::from_reserved(Vec::with_capacity(n), n, warm)
        }

        fn ptr(&mut self) -> *mut f64 {
            self.v.as_mut_ptr()
        }
    }

    #[test]
    fn outbuf_does_not_expose_uninitialized_elements() {
        let out = OutBuf::warmup(5, 2);
        assert_eq!(out.v.len(), 0);
    }

    #[test]
    fn outbuf_set_and_finish() {
        let mut out = OutBuf::warmup(5, 2);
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
    fn outbuf_ptr_walk() {
        let mut out = OutBuf::warmup(4, 1);
        let p = out.ptr();
        // SAFETY: writes the valid region [1, 4).
        unsafe {
            for i in 1..4 {
                *p.add(i) = i as f64;
            }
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
        let mut out = OutBuf::warmup(3, 0);
        // SAFETY: both rows are below the buffer's length 3.
        unsafe {
            out.set(0, 1.0);
            out.set(2, 3.0); // skip slot 1
        }
        // SAFETY: test exercises the debug poison assertion; all slots initialized in release.
        let _ = unsafe { out.finish() };
    }

    #[test]
    fn build_f64_writes_every_slot() {
        let out = build_f64(5, |s| {
            for (i, slot) in s.iter_mut().enumerate() {
                slot.write(i as f64 * 2.0);
            }
        });
        assert_eq!(out, vec![0.0, 2.0, 4.0, 6.0, 8.0]);
    }

    #[test]
    fn build_f64_warmup_then_valid() {
        let out = build_f64(4, |s| {
            s[0].write(f64::NAN);
            s[1].write(f64::NAN);
            s[2].write(10.0);
            s[3].write(20.0);
        });
        assert!(out[0].is_nan() && out[1].is_nan());
        assert_eq!(&out[2..], &[10.0, 20.0]);
    }

    #[test]
    #[should_panic(expected = "left unwritten")]
    #[cfg(debug_assertions)]
    fn build_f64_catches_a_missed_slot() {
        // Deliberately skip slot 1 — the poison survives, so debug aborts.
        let _ = build_f64(3, |s| {
            s[0].write(1.0);
            s[2].write(3.0);
        });
    }
}
