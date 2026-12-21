//! AR7 quantized-reservation storage publication, foreign-owner adoption,
//! fallible export keepalives, and cross-ledger serving leases for [`Buffer<T>`].

use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};

use crate::budget::{
    try_alloc_exact_vec, KeepAlive, LeaseBag, MemoryBudget, MemoryHold, MemoryReservation,
    OwnerChargeClass, OwnerDescriptor, RefSlot,
};
use crate::materialization::{AdmittedArc, AllocationOwner};
use crate::missing::InputFact;
use crate::{Result, VolasError};

use super::{
    Allocation, Buffer, Element, ForeignAllocation, Owner, SharedAllocation, SlabAllocation,
    IMMUTABLE_UNKNOWN, NO_NAN, UNKNOWN,
};

fn empty_arc_guard() -> Arc<dyn std::any::Any + Send + Sync> {
    static EMPTY: OnceLock<Arc<dyn std::any::Any + Send + Sync>> = OnceLock::new();
    EMPTY.get_or_init(|| Arc::new(())).clone()
}

impl<T: Element> Buffer<T> {
    /// Atomically publish a newly allocated `Vec<T>` together with its backing
    /// [`MemoryReservation`] into a shared [`Buffer<T>`] (AR7 §5.1).
    ///
    /// On OS allocator OOM while allocating the owner control block, `values`
    /// is dropped strictly BEFORE `res` refunds the ledger, returning
    /// `Err(VolasError::Memory)` with `MemoryRefusalOrigin::Allocator`.
    #[doc(hidden)]
    pub fn try_from_vec_with_reservation(
        values: Vec<T>,
        res: MemoryReservation,
    ) -> Result<Self> {
        if values.capacity() == 0 {
            drop(values);
            drop(res);
            return Ok(Self::empty());
        }
        let slot = match RefSlot::try_alloc(
            AllocationOwner::untracked_with_bytes(
                SharedAllocation::<T>::VEC_OWNER_BYTES as u128,
                "buffer owner",
            ),
            "buffer owner",
        ) {
            Ok(slot) => slot,
            Err(_) => {
                // AR7 §5.1: destroy backing memory strictly BEFORE refunding `res`.
                drop(values);
                drop(res);
                return Err(VolasError::allocator_failure(1, "buffer owner"));
            }
        };
        let len = values.len();
        let mut alloc = Allocation::new(values);
        alloc.ar7_hold = res.into_hold_infallible();
        let ptr = alloc.ptr();
        let shared = SharedAllocation::from_ref_handle(slot.init(alloc));
        Ok(Self::with(ptr, len, Owner::Shared(shared), UNKNOWN))
    }

    /// Publish a `Vec<T>` and mark it known NaN-free.
    #[doc(hidden)]
    pub fn try_from_vec_with_reservation_no_nan(
        values: Vec<T>,
        res: MemoryReservation,
    ) -> Result<Self> {
        let out = Self::try_from_vec_with_reservation(values, res)?;
        out.set_nan_state(NO_NAN);
        Ok(out)
    }

    /// Allocate and publish a `Buffer<T>` copied from `slice` on `res` by
    /// carving its exact retained hold from `res`.
    #[doc(hidden)]
    pub fn try_from_slice_funded(
        slice: &[T],
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<Self> {
        if slice.is_empty() {
            return Ok(Self::empty());
        }
        let mut vec = try_alloc_exact_vec::<T>(slice.len(), res, role)?;
        vec.extend_from_slice(slice);
        let bytes = (vec.capacity() as u128).saturating_mul(std::mem::size_of::<T>() as u128);
        let carved = res.carve_retained(bytes.min(u64::MAX as u128) as u64, role)?;
        Self::try_from_vec_with_reservation(vec, carved)
    }

    /// Copy `self[start..start + len]` into a fresh owned `Buffer<T>` with
    /// `spare` trailing capacity funded from `res`.
    #[doc(hidden)]
    pub fn try_copy_range_funded(
        &self,
        start: usize,
        len: usize,
        spare: usize,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<Self> {
        let cap = len
            .checked_add(spare)
            .ok_or_else(|| crate::materialization::capacity_overflow(role))?;
        if cap == 0 {
            return Ok(Self::empty());
        }
        let src = &self.as_slice()[start..start + len];
        let mut vec = try_alloc_exact_vec::<T>(cap, res, role)?;
        vec.extend_from_slice(src);
        let bytes = (vec.capacity() as u128).saturating_mul(std::mem::size_of::<T>() as u128);
        let carved = res.carve_retained(bytes.min(u64::MAX as u128) as u64, role)?;
        let out = Self::try_from_vec_with_reservation(vec, carved)?;
        if self.nan_state() == NO_NAN {
            out.set_nan_state(NO_NAN);
        }
        Ok(out)
    }

    /// Construct a zero-copy foreign buffer classified as
    /// [`OwnerChargeClass::ExcludedProducer`] (M10: 0 chargeable bytes).
    ///
    /// # Safety
    /// Same pointer, alignment, initialization, and immutability requirements
    /// as [`Buffer::from_foreign`]. `keepalive` must keep `[ptr, ptr + len)`
    /// alive and immutable until dropped.
    #[doc(hidden)]
    pub unsafe fn try_from_foreign_excluded(
        ptr: NonNull<T>,
        len: usize,
        keepalive: KeepAlive,
    ) -> Result<Self> {
        let slot = match RefSlot::try_alloc(
            AllocationOwner::untracked_with_bytes(
                Self::FOREIGN_OWNER_BYTES as u128,
                "borrowed buffer owner",
            ),
            "borrowed buffer owner",
        ) {
            Ok(slot) => slot,
            Err(_) => {
                drop(keepalive);
                return Err(VolasError::allocator_failure(1, "borrowed buffer owner"));
            }
        };
        let bytes = (len as u128).saturating_mul(std::mem::size_of::<T>() as u128);
        let foreign = AdmittedArc::from_ref_handle(slot.init(ForeignAllocation {
            guard: empty_arc_guard(),
            ar7_keepalive: keepalive,
            values_owner: AllocationOwner::untracked("borrowed buffer values"),
            ar7_class: OwnerChargeClass::ExcludedProducer,
            bytes,
        }));
        Ok(Self::with(ptr, len, Owner::Foreign(foreign), UNKNOWN))
    }

    /// Construct a zero-copy foreign buffer classified as
    /// [`OwnerChargeClass::Tracked`] with an already-funded [`MemoryReservation`].
    ///
    /// On OOM while allocating the foreign header, `keepalive` drops strictly
    /// BEFORE `res` refunds the ledger (AR7 §5.1).
    ///
    /// # Safety
    /// Same pointer, alignment, initialization, and immutability requirements
    /// as [`Buffer::from_foreign`].
    #[doc(hidden)]
    pub unsafe fn try_from_foreign_tracked(
        ptr: NonNull<T>,
        len: usize,
        keepalive: KeepAlive,
        res: MemoryReservation,
        chargeable_bytes: u64,
    ) -> Result<Self> {
        let slot = match RefSlot::try_alloc(
            AllocationOwner::untracked_with_bytes(
                Self::FOREIGN_OWNER_BYTES as u128,
                "borrowed buffer owner",
            ),
            "borrowed buffer owner",
        ) {
            Ok(slot) => slot,
            Err(_) => {
                drop(keepalive);
                drop(res);
                return Err(VolasError::allocator_failure(1, "borrowed buffer owner"));
            }
        };
        let hold = res.into_hold_infallible();
        let foreign = AdmittedArc::from_ref_handle(slot.init(ForeignAllocation {
            guard: empty_arc_guard(),
            ar7_keepalive: keepalive,
            values_owner: AllocationOwner::untracked("borrowed buffer values"),
            ar7_class: OwnerChargeClass::Tracked {
                hold,
                chargeable_bytes,
            },
            bytes: u128::from(chargeable_bytes),
        }));
        Ok(Self::with(ptr, len, Owner::Foreign(foreign), UNKNOWN))
    }

    /// Move a uniquely owned buffer into `(Vec<T>, MemoryHold)` with zero copy,
    /// or allocate and copy a shared/foreign/slab buffer onto `res`.
    #[doc(hidden)]
    pub fn try_into_vec_funded(
        self,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<(Vec<T>, MemoryHold)> {
        let ptr = self.ptr;
        let len = self.len;
        let leases = self.leases;
        match self.owner {
            Owner::Shared(shared) => match shared.try_into_sole_allocation() {
                Ok(Some(mut alloc)) => {
                    let values = alloc.take_vec(len);
                    let hold = std::mem::replace(&mut alloc.ar7_hold, MemoryHold::empty());
                    drop(leases);
                    if !hold.is_empty() && res.budget().is_some_and(|b| hold.shares_ledger(&b)) {
                        Ok((values, hold))
                    } else {
                        let actual = (values.capacity() as u128)
                            .saturating_mul(std::mem::size_of::<T>() as u128);
                        if actual > 0 {
                            res.try_grow(actual, role)?;
                            let carved =
                                res.carve_retained(actual.min(u64::MAX as u128) as u64, role)?;
                            drop(hold);
                            Ok((values, carved.into_hold_infallible()))
                        } else {
                            drop(hold);
                            Ok((values, MemoryHold::empty()))
                        }
                    }
                }
                Ok(None) => {
                    drop(leases);
                    Ok((Vec::new(), MemoryHold::empty()))
                }
                Err(shared) => {
                    // SAFETY: `shared` keeps `[ptr, ptr + len)` alive across copy.
                    let slice = unsafe { std::slice::from_raw_parts(ptr.as_ptr(), len) };
                    let mut out = try_alloc_exact_vec::<T>(len, res, role)?;
                    out.extend_from_slice(slice);
                    let actual = (out.capacity() as u128)
                        .saturating_mul(std::mem::size_of::<T>() as u128);
                    let carved = res.carve_retained(actual.min(u64::MAX as u128) as u64, role)?;
                    drop(shared);
                    drop(leases);
                    Ok((out, carved.into_hold_infallible()))
                }
            },
            Owner::Foreign(guard) => {
                // SAFETY: `guard` keeps `[ptr, ptr + len)` alive across copy.
                let slice = unsafe { std::slice::from_raw_parts(ptr.as_ptr(), len) };
                let mut out = try_alloc_exact_vec::<T>(len, res, role)?;
                out.extend_from_slice(slice);
                let actual = (out.capacity() as u128)
                    .saturating_mul(std::mem::size_of::<T>() as u128);
                let carved = res.carve_retained(actual.min(u64::MAX as u128) as u64, role)?;
                drop(guard);
                drop(leases);
                Ok((out, carved.into_hold_infallible()))
            }
            Owner::Slab(slab) => {
                // SAFETY: `slab` keeps `[ptr, ptr + len)` alive across copy.
                let slice = unsafe { std::slice::from_raw_parts(ptr.as_ptr(), len) };
                let mut out = try_alloc_exact_vec::<T>(len, res, role)?;
                out.extend_from_slice(slice);
                let actual = (out.capacity() as u128)
                    .saturating_mul(std::mem::size_of::<T>() as u128);
                let carved = res.carve_retained(actual.min(u64::MAX as u128) as u64, role)?;
                drop(slab);
                drop(leases);
                Ok((out, carved.into_hold_infallible()))
            }
        }
    }

    /// Whether this buffer is a zero-copy excluded external producer buffer (M10).
    /// Unlike `is_borrowed()`, this distinguishes excluded producer buffers from
    /// tracked foreign buffers and slabs (AR7-13).
    #[doc(hidden)]
    #[inline]
    pub fn is_excluded_producer(&self) -> bool {
        matches!(
            &self.owner,
            Owner::Foreign(owner) if matches!(owner.ar7_class, OwnerChargeClass::ExcludedProducer)
        )
    }

    /// Chargeable backing capacity in bytes for AR7 cross-ledger serving admission.
    #[doc(hidden)]
    #[inline]
    pub fn chargeable_bytes(&self) -> u64 {
        match &self.owner {
            Owner::Shared(_) => self.allocated_bytes().min(u64::MAX as u128) as u64,
            Owner::Foreign(owner) => match &owner.ar7_class {
                OwnerChargeClass::Tracked { chargeable_bytes, .. }
                | OwnerChargeClass::UntrackedChargeable { chargeable_bytes } => *chargeable_bytes,
                OwnerChargeClass::ExcludedProducer => 0,
            },
            Owner::Slab(slab) => (slab.values.capacity() as u128)
                .saturating_mul(std::mem::size_of::<T>() as u128)
                .min(u64::MAX as u128) as u64,
        }
    }

    /// AR7 backing-owner descriptor for cross-ledger serving admission.
    #[doc(hidden)]
    pub fn owner_descriptor(&self) -> Option<OwnerDescriptor> {
        match &self.owner {
            Owner::Shared(shared) => {
                let arc = shared.arc()?;
                let bytes = self.chargeable_bytes();
                if bytes == 0 {
                    return None;
                }
                let ledger_id = arc.ar7_hold.ledger_id();
                Some(OwnerDescriptor {
                    owner_id: AdmittedArc::allocation_id(arc),
                    ledger_id,
                    chargeable_bytes: bytes,
                    excluded: false,
                })
            }
            Owner::Foreign(owner) => Some(owner.ar7_class.descriptor(AdmittedArc::allocation_id(owner))),
            Owner::Slab(slab) => {
                let bytes = self.chargeable_bytes();
                if bytes == 0 {
                    return None;
                }
                Some(OwnerDescriptor {
                    owner_id: AdmittedArc::allocation_id(slab),
                    ledger_id: slab.ar7_hold.ledger_id(),
                    chargeable_bytes: bytes,
                    excluded: false,
                })
            }
        }
    }

    /// Borrow the cross-ledger serving leases attached to this buffer view.
    #[doc(hidden)]
    #[inline]
    pub fn leases(&self) -> &LeaseBag {
        &self.leases
    }

    /// Attach live cross-ledger serving leases belonging to this buffer's backing owner.
    #[doc(hidden)]
    pub fn attach_leases(&mut self, leases: &LeaseBag) -> Result<()> {
        if leases.is_empty() {
            return Ok(());
        }
        let Some(desc) = self.owner_descriptor() else {
            return Ok(());
        };
        if desc.excluded || desc.chargeable_bytes == 0 {
            return Ok(());
        }
        self.leases.attach_for_owner(desc.owner_id, leases)
    }

    /// Admit this buffer's backing owner onto `serving` and attach any acquired
    /// lease onto `self` (0 extra debit if excluded or already on `serving`).
    #[doc(hidden)]
    pub fn admit_on(&mut self, serving: &MemoryBudget, role: &'static str) -> Result<()> {
        if let Some(desc) = self.owner_descriptor() {
            let bag = LeaseBag::admit_owners([desc], serving, role)?;
            self.leases.merge_from(&bag)?;
        }
        Ok(())
    }

    /// Replace any serving leases on `ledger_id` for this buffer's backing owner.
    #[doc(hidden)]
    pub fn replace_leases_for_ledger(
        &mut self,
        ledger_id: usize,
        replacement: LeaseBag,
    ) -> Result<()> {
        match self.owner_descriptor() {
            Some(desc) if !desc.excluded && desc.chargeable_bytes > 0 => self
                .leases
                .replace_for_ledger_owner(ledger_id, desc.owner_id, &replacement),
            _ => self.leases.replace_for_ledger(ledger_id, LeaseBag::empty()),
        }
    }
}

impl<T: Element + Send + Sync + 'static> Buffer<T> {
    /// Fallibly create an export [`KeepAlive`] keeping this buffer's backing
    /// storage and active cross-ledger serving leases alive (AR7 §4.3, §5.1).
    #[doc(hidden)]
    pub fn try_keepalive(&self) -> Result<KeepAlive> {
        let leases = self.leases.clone();
        match &self.owner {
            Owner::Shared(shared) => {
                let Some(arc) = shared.arc() else {
                    return if leases.is_empty() {
                        Ok(KeepAlive::empty())
                    } else {
                        KeepAlive::try_new((), MemoryHold::empty(), leases, "export keepalive")
                    };
                };
                arc.publish(self.len);
                KeepAlive::try_new(arc.clone(), MemoryHold::empty(), leases, "export keepalive")
            }
            Owner::Foreign(foreign) => KeepAlive::try_new(
                foreign.clone(),
                MemoryHold::empty(),
                leases,
                "export keepalive",
            ),
            Owner::Slab(slab) => {
                KeepAlive::try_new(slab.clone(), MemoryHold::empty(), leases, "export keepalive")
            }
        }
    }

    /// Publish a contiguous immutable slab backed by `res`, returning a
    /// sub-range slicer sharing the single backing owner.
    #[doc(hidden)]
    pub fn try_slab_with_reservation(
        values: Vec<T>,
        res: MemoryReservation,
    ) -> Result<impl Fn(std::ops::Range<usize>, bool, Option<InputFact>) -> Option<Self> + use<T>>
    {
        let slot = match RefSlot::try_alloc(
            AllocationOwner::untracked_with_bytes(
                AdmittedArc::<SlabAllocation<T>>::allocation_bytes(),
                "float slab owner",
            ),
            "float slab owner",
        ) {
            Ok(slot) => slot,
            Err(_) => {
                drop(values);
                drop(res);
                return Err(VolasError::allocator_failure(1, "float slab owner"));
            }
        };
        let hold = res.into_hold_infallible();
        let slab = AdmittedArc::from_ref_handle(slot.init(SlabAllocation {
            values,
            values_owner: AllocationOwner::untracked("float slab values"),
            ar7_hold: hold,
        }));
        Ok(
            move |range: std::ops::Range<usize>, nan_free: bool, input: Option<InputFact>| {
                let values = slab.values.as_slice().get(range)?;
                let ptr = NonNull::from(values).cast::<T>();
                let buffer =
                    Self::with(ptr, values.len(), Owner::Slab(slab.clone()), IMMUTABLE_UNKNOWN);
                let absence = input.and_then(InputFact::subrange);
                if nan_free || absence.is_some() {
                    buffer.set_nan_state(NO_NAN);
                }
                if let Some(fact) = absence {
                    buffer.set_input_state(fact as u8);
                }
                Some(buffer)
            },
        )
    }
}
