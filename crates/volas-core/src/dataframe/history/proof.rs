//! Bounded proof pages sized before a checkpoint publication is admitted.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::ops::Deref;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use crate::{MemoryBudget, Result};

use super::CheckpointBinding;

const PROOFS: usize = 32;
const EMPTY: u8 = 0;
const WRITING: u8 = 1;
const READY: u8 = 2;

struct Slot {
    index: u8,
    count: u8,
    status: AtomicU8,
    binding: UnsafeCell<MaybeUninit<CheckpointBinding>>,
}

// SAFETY: one writer claims the slot and publishes it with release ordering.
unsafe impl Sync for Slot {}

impl Slot {
    fn publish(&self, binding: CheckpointBinding) {
        assert!(self.status.compare_exchange(EMPTY, WRITING, Ordering::Relaxed, Ordering::Relaxed).is_ok(),
            "unused checkpoint proof slot");
        // SAFETY: the successful initializer has exclusive access to this empty slot.
        unsafe { (*self.binding.get()).write(binding) };
        self.status.store(READY, Ordering::Release);
    }

    fn binding(&self) -> &CheckpointBinding {
        assert_eq!(self.status.load(Ordering::Acquire), READY, "published checkpoint proof");
        // SAFETY: the release store published the write, and the binding never changes again.
        unsafe { (*self.binding.get()).assume_init_ref() }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        if *self.status.get_mut() == READY {
            // SAFETY: this slot owns the initialized binding and has no readers left.
            unsafe { self.binding.get_mut().assume_init_drop() };
        }
    }
}

type Page = [Slot];

/// The page layout of a publication is independent of earlier publications.
pub(super) struct ProofBatch {
    full: usize,
    tail: usize,
}

impl ProofBatch {
    pub(super) fn new(count: usize) -> Self {
        Self { full: count / PROOFS, tail: count % PROOFS }
    }

    pub(super) fn allocated_bytes(&self) -> u128 {
        self.full as u128 * Proof::page_bytes(PROOFS)
            + if self.tail == 0 { 0 } else { Proof::page_bytes(self.tail) }
    }

    pub(super) fn publish<T>(
        self,
        mut next: impl FnMut() -> Result<(CheckpointBinding, T)>,
        mut push: impl FnMut(Proof, T),
    ) -> Result<()> {
        let pages = std::iter::repeat_n(PROOFS, self.full).chain((self.tail != 0).then_some(self.tail));
        for count in pages {
            let page = Proof::allocate_page(count)?;
            for index in 0..count {
                let (binding, value) = next()?;
                push(Proof::publish(page.clone(), index, binding), value);
            }
        }
        Ok(())
    }
}

/// One strong page reference, pointing at its slot. The slot's immutable metadata
/// recovers the slice pointer required by Arc while keeping a one-word handle.
pub(super) struct Proof(NonNull<Slot>);

// SAFETY: the handle owns a strong Arc reference to a Send + Sync page.
unsafe impl Send for Proof {}
// SAFETY: the handle only exposes the immutable, initialized slot.
unsafe impl Sync for Proof {}

impl Proof {
    fn page_bytes(count: usize) -> u128 {
        let header = (2 * size_of::<usize>()).next_multiple_of(align_of::<Slot>());
        header as u128 + count as u128 * size_of::<Slot>() as u128
    }

    fn allocate_page(count: usize) -> Result<Arc<Page>> {
        debug_assert!((1..=PROOFS).contains(&count));
        MemoryBudget::host_default().check_transient(count, Self::page_bytes(count), "checkpoint binding page")?;
        let mut page = Arc::new_uninit_slice(count);
        for (index, slot) in Arc::get_mut(&mut page).expect("new proof page").iter_mut().enumerate() {
            slot.write(Slot {
                index: index as u8,
                count: count as u8,
                status: AtomicU8::new(EMPTY),
                binding: UnsafeCell::new(MaybeUninit::uninit()),
            });
        }
        // SAFETY: every slot is initialized, including the marker for its empty binding.
        Ok(unsafe { page.assume_init() })
    }

    fn publish(page: Arc<Page>, index: usize, binding: CheckpointBinding) -> Self {
        page[index].publish(binding);
        let base = Arc::into_raw(page).cast::<Slot>();
        // SAFETY: index was just checked against the page. Its Arc reference is now ours.
        Self(unsafe { NonNull::new_unchecked(base.add(index).cast_mut()) })
    }

    pub(super) fn new(binding: CheckpointBinding) -> Result<Self> {
        let mut binding = Some(binding);
        let mut point = None;
        ProofBatch::new(1).publish(
            || Ok((binding.take().expect("one proof input"), ())),
            |proof, ()| point = Some(proof),
        )?;
        Ok(point.expect("one proof output"))
    }

    fn slot(&self) -> &Slot {
        // SAFETY: our strong page reference keeps the slot live for the borrow.
        unsafe { self.0.as_ref() }
    }

    fn page(&self) -> *const Page {
        let slot = self.slot();
        // SAFETY: index is the distance from this slot to the start of the same Arc slice.
        let base = unsafe { self.0.as_ptr().sub(slot.index.into()) };
        ptr::slice_from_raw_parts(base, slot.count.into())
    }

    pub(super) fn allocated_bytes(&self) -> u128 {
        Self::page_bytes(self.slot().count.into())
    }

    pub(super) fn resident_bytes(&self, previous: &mut Option<usize>) -> u128 {
        let page = self.page().cast::<Slot>().addr();
        if previous.replace(page) == Some(page) { 0 } else { self.allocated_bytes() }
    }
}

impl Clone for Proof {
    fn clone(&self) -> Self {
        // SAFETY: self holds a live strong Arc reference to this exact slice.
        unsafe { Arc::increment_strong_count(self.page()) };
        Self(self.0)
    }
}

impl Drop for Proof {
    fn drop(&mut self) {
        // SAFETY: relinquish the one strong reference that this handle owns.
        unsafe { Arc::decrement_strong_count(self.page()) };
    }
}

impl Deref for Proof {
    type Target = CheckpointBinding;

    fn deref(&self) -> &CheckpointBinding {
        self.slot().binding()
    }
}

impl std::fmt::Debug for Proof {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.deref().fmt(f)
    }
}

impl PartialEq for Proof {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0 || **self == **other
    }
}
