use std::any::Any;
use std::ptr::NonNull;
use std::sync::Arc;

use crate::materialization::{AdmittedVec, AllocSink, AllocationOwner, BudgetScope, StateLock};
use crate::missing::InputFact;
use crate::Result;

use super::{
    Allocation, Buffer, Element, ForeignAllocation, Owner, SharedAllocation, SlabAllocation,
    IMMUTABLE_UNKNOWN, NO_NAN, UNKNOWN,
};

/// Charge stored with the allocation and shared by its views.
#[derive(Default)]
pub(crate) struct StorageCharge(StateLock<Option<AllocationOwner>>);

impl StorageCharge {
    pub(crate) fn owned(owner: AllocationOwner) -> Self {
        Self(StateLock::new(Some(owner)))
    }

    pub(crate) fn effective_bytes(&self, fallback: u128) -> u128 {
        let guard = self.0.lock();
        match guard.as_ref() {
            Some(owner) if owner.bytes() != 0 => owner.bytes(),
            _ => fallback,
        }
    }

    pub(crate) fn admit(
        &self,
        scope: &mut BudgetScope<'_>,
        count: usize,
        bytes: u128,
        role: &'static str,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let mut owner = self.0.lock();
        if let Some(owner) = owner.as_ref() {
            return owner.admit_in(scope);
        }
        let reservation = scope.sink(role).reserve(count, bytes)?;
        *owner = Some(reservation.publish_from_scope(scope, bytes)?);
        Ok(())
    }
}

impl std::fmt::Debug for StorageCharge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StorageCharge")
    }
}

/// Single-traversal ownership descriptor shared by `admit_storage_in` and
/// `admit_storage_bytes` (V-11).
pub(crate) enum OwnerVisit<'a> {
    Owner {
        owner: &'a AllocationOwner,
        count: usize,
        fallback_bytes: u128,
        role: &'static str,
    },
    StorageCharge {
        charge: &'a StorageCharge,
        count: usize,
        bytes: u128,
        role: &'static str,
    },
    ZoneRules(&'a crate::tz::ZoneRules),
}

impl OwnerVisit<'_> {
    #[inline]
    pub(crate) fn identity(&self) -> usize {
        match self {
            Self::Owner { owner, .. } => (*owner as *const AllocationOwner).addr(),
            Self::StorageCharge { charge, .. } => (*charge as *const StorageCharge).addr(),
            Self::ZoneRules(rules) => (*rules as *const crate::tz::ZoneRules).addr(),
        }
    }

    #[inline]
    pub(crate) fn bytes(&self) -> u128 {
        match self {
            Self::Owner {
                owner,
                fallback_bytes,
                ..
            } => {
                let recorded = owner.bytes();
                if recorded != 0 {
                    recorded
                } else {
                    *fallback_bytes
                }
            }
            Self::StorageCharge { charge, bytes, .. } => charge.effective_bytes(*bytes),
            Self::ZoneRules(rules) => rules.storage_bytes(),
        }
    }

    #[inline]
    pub(crate) fn admit_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        match self {
            Self::Owner {
                owner,
                count,
                fallback_bytes,
                role,
            } => owner.admit_bytes_in(scope, *count, *fallback_bytes, role),
            Self::StorageCharge {
                charge,
                count,
                bytes,
                role,
            } => charge.admit(scope, *count, *bytes, role),
            Self::ZoneRules(rules) => rules.admit_storage_in(scope),
        }
    }
}

impl<T: Element> Buffer<T> {
    /// Publish a newly allocated `AdmittedVec<T>` as a funded `Buffer<T>`,
    /// funding the shared header via `sink`.
    pub fn from_admitted(
        values: AdmittedVec<T>,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Self> {
        let (values, owner) = values.into_parts();
        if values.capacity() == 0 {
            return Ok(Self::empty());
        }
        let len = values.len();
        let mut allocation = Allocation::new(values);
        allocation.values_owner = owner;
        let ptr = allocation.ptr();
        let shared = sink.with_role("buffer owner").arc(allocation)?;
        Ok(Self::with(
            ptr,
            len,
            Owner::Shared(SharedAllocation::from_admitted_arc(shared)),
            UNKNOWN,
        ))
    }

    pub(crate) fn from_admitted_no_nan(
        values: AdmittedVec<T>,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Self> {
        let out = Self::from_admitted(values, sink)?;
        out.set_nan_state(NO_NAN);
        Ok(out)
    }

    /// Construct a zero-copy foreign buffer carrying an already-funded
    /// `AllocationOwner` for the retained foreign slice; reserves the foreign
    /// header from `sink`.
    ///
    /// # Safety
    /// Same pointer, alignment, initialization, and immutability requirements
    /// as `Buffer::from_foreign`. `owner` must fund the retained foreign bytes.
    pub unsafe fn from_foreign_owned(
        ptr: NonNull<T>,
        len: usize,
        keepalive: Arc<dyn Any + Send + Sync>,
        owner: AllocationOwner,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Self> {
        let bytes = owner.bytes();
        let foreign = sink.with_role("borrowed buffer owner").arc(ForeignAllocation {
            guard: keepalive,
            values_owner: owner,
            bytes,
        })?;
        Ok(Buffer::with(ptr, len, Owner::Foreign(foreign), UNKNOWN))
    }

    /// Move a uniquely owned buffer into an `AdmittedVec<T>` preserving its
    /// `AllocationOwner` with zero copy, or allocate and copy a shared/foreign/slab
    /// buffer on `sink`.
    pub fn into_admitted_vec(self, sink: &mut AllocSink<'_, '_>) -> Result<AdmittedVec<T>> {
        let ptr = self.ptr;
        let len = self.len;
        match self.owner {
            Owner::Shared(shared) => match shared.try_into_sole_allocation() {
                Ok(Some(mut alloc)) => {
                    let values = alloc.take_vec(len);
                    let owner = if alloc.values_owner.shares_ledger(sink) {
                        std::mem::replace(
                            &mut alloc.values_owner,
                            AllocationOwner::untracked("buffer values"),
                        )
                    } else {
                        let actual = std::alloc::Layout::array::<T>(values.capacity())
                            .map_err(|_| crate::materialization::capacity_overflow("buffer values"))?
                            .size() as u128;
                        sink.carve_owner(values.capacity(), actual)?
                    };
                    Ok(AdmittedVec::from_parts(values, owner))
                }
                Ok(None) => sink.vec(0),
                Err(shared) => {
                    // SAFETY: `shared` keeps the backing storage alive across the copy.
                    let slice = unsafe { std::slice::from_raw_parts(ptr.as_ptr(), len) };
                    let mut out = sink.vec(len)?;
                    out.try_extend_from_slice(slice, sink)?;
                    drop(shared);
                    Ok(out)
                }
            },
            Owner::Foreign(guard) => {
                // SAFETY: `guard` keeps the foreign range alive across the copy.
                let slice = unsafe { std::slice::from_raw_parts(ptr.as_ptr(), len) };
                let mut out = sink.vec(len)?;
                out.try_extend_from_slice(slice, sink)?;
                drop(guard);
                Ok(out)
            }
            Owner::Slab(slab) => {
                // SAFETY: `slab` keeps the backing slab alive across the copy.
                let slice = unsafe { std::slice::from_raw_parts(ptr.as_ptr(), len) };
                let mut out = sink.vec(len)?;
                out.try_extend_from_slice(slice, sink)?;
                drop(slab);
                Ok(out)
            }
        }
    }

    /// Slice an uncharged foreign buffer zero-copy, funding only the small
    /// `ForeignAllocation` header on `scope`. Returns `None` for owned buffers
    /// or charged internal slabs.
    pub(crate) fn slice_borrowed_in(
        &self,
        start: usize,
        end: usize,
        scope: &mut BudgetScope<'_>,
    ) -> Result<Option<Self>> {
        let Owner::Foreign(owner) = &self.owner else {
            return Ok(None);
        };
        if owner.values_owner.is_tracked() {
            return Ok(None);
        }
        let Some(slice) = self.as_slice().get(start..end) else {
            return Ok(None);
        };
        let ptr = NonNull::new(slice.as_ptr() as *mut T).unwrap_or(NonNull::dangling());
        let len = slice.len();
        let bytes = (len as u128).saturating_mul(size_of::<T>() as u128);
        let foreign = scope.sink("borrowed buffer owner").arc(ForeignAllocation {
            guard: Arc::clone(&owner.guard),
            values_owner: AllocationOwner::untracked("borrowed buffer values"),
            bytes,
        })?;
        let out = Buffer::with(
            ptr,
            len,
            Owner::Foreign(foreign),
            if self.nan_state() == NO_NAN {
                NO_NAN
            } else {
                UNKNOWN
            },
        );
        out.set_input_state(self.subrange_input_state());
        Ok(Some(out))
    }

    pub(crate) fn visit_owners(&self, f: &mut impl FnMut(OwnerVisit<'_>)) {
        match &self.owner {
            Owner::Shared(shared) => {
                let Some(arc) = shared.arc() else {
                    return;
                };
                f(OwnerVisit::Owner {
                    owner: arc.owner(),
                    count: 1,
                    fallback_bytes: 0,
                    role: "buffer owner",
                });
                f(OwnerVisit::Owner {
                    owner: &arc.values_owner,
                    count: self.len,
                    fallback_bytes: self.allocated_bytes(),
                    role: "buffer values",
                });
            }
            Owner::Foreign(owner) => {
                f(OwnerVisit::Owner {
                    owner: owner.owner(),
                    count: 1,
                    fallback_bytes: 0,
                    role: "borrowed buffer owner",
                });
                if owner.values_owner.bytes() != 0 {
                    f(OwnerVisit::Owner {
                        owner: &owner.values_owner,
                        count: self.len,
                        fallback_bytes: 0,
                        role: "foreign buffer",
                    });
                }
            }
            Owner::Slab(slab) => {
                f(OwnerVisit::Owner {
                    owner: slab.owner(),
                    count: 1,
                    fallback_bytes: 0,
                    role: "float slab owner",
                });
                f(OwnerVisit::Owner {
                    owner: &slab.values_owner,
                    count: self.len,
                    fallback_bytes: self.allocated_bytes(),
                    role: "float slab values",
                });
            }
        }
    }

    pub(crate) fn admit_storage_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        let mut res = Ok(());
        self.visit_owners(&mut |visit| {
            if res.is_ok() {
                res = visit.admit_in(scope);
            }
        });
        res
    }
}

impl<T: Element + Send + Sync + 'static> Buffer<T> {
    pub(crate) fn admitted_slab_in(
        values: AdmittedVec<T>,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<impl Fn(std::ops::Range<usize>, bool, Option<InputFact>) -> Option<Self> + use<T>>
    {
        let (values, values_owner) = values.into_parts();
        let slab = sink.with_role("float slab owner").arc(SlabAllocation {
            values,
            values_owner,
        })?;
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
