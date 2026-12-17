use std::any::Any;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use crate::materialization::{AdmittedVec, AdmittedWorkspace, AllocationOwner, BudgetScope};
use crate::missing::InputFact;
use crate::Result;

use super::{
    Allocation, Buffer, Element, ForeignAllocation, Owner, SharedAllocation, IMMUTABLE_UNKNOWN,
    NO_NAN, UNKNOWN,
};

/// Charge stored with the allocation and shared by its views.
#[derive(Default)]
pub(crate) struct StorageCharge(Mutex<Option<AllocationOwner>>);

impl StorageCharge {
    pub(crate) fn owned(owner: AllocationOwner) -> Self {
        Self(Mutex::new(Some(owner)))
    }

    pub(crate) fn admit(
        &self, scope: &mut BudgetScope<'_>, count: usize, bytes: u128, role: &'static str,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let mut owner = self.0.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(owner) = owner.as_ref() {
            return owner.admit_in(scope);
        }
        let reservation = scope.workspace(role).reserve(count, bytes)?;
        *owner = Some(reservation.publish_from_scope(scope, bytes)?);
        Ok(())
    }

    pub(crate) fn is_attached(&self) -> bool {
        self.0.lock().unwrap_or_else(|error| error.into_inner()).is_some()
    }
}

impl std::fmt::Debug for StorageCharge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StorageCharge")
    }
}

impl<T: Element> Buffer<T> {
    /// Publish a newly allocated `AdmittedVec<T>` as a funded `Buffer<T>`,
    /// reserving the `Arc` header from `workspace` via `into_owner`.
    pub fn from_admitted(
        values: AdmittedVec<T>,
        workspace: &AdmittedWorkspace,
    ) -> Result<Self> {
        let (values, owner) = values.into_parts();
        if values.capacity() == 0 {
            return Ok(Self::empty());
        }
        let header_bytes = Self::VEC_OWNER_BYTES as u128;
        let header = workspace
            .with_role("buffer owner")
            .reserve(1, header_bytes)?
            .into_owner(header_bytes)?;
        let len = values.len();
        let mut allocation = Allocation::new(values);
        allocation.values_charge = StorageCharge::owned(owner);
        allocation.header_charge = StorageCharge::owned(header);
        Ok(Self::with(
            allocation.ptr(),
            len,
            Owner::Shared(SharedAllocation::from_vec_owner(allocation)),
            UNKNOWN,
        ))
    }

    pub(crate) fn from_admitted_no_nan(
        values: AdmittedVec<T>,
        workspace: &AdmittedWorkspace,
    ) -> Result<Self> {
        let out = Self::from_admitted(values, workspace)?;
        out.set_nan_state(NO_NAN);
        Ok(out)
    }

    /// Construct a zero-copy foreign buffer carrying an already-funded
    /// `AllocationOwner` for the retained foreign slice; reserves the foreign
    /// header from `workspace`.
    ///
    /// # Safety
    /// Same pointer, alignment, initialization, and immutability requirements
    /// as `Buffer::from_foreign`. `owner` must fund the retained foreign bytes.
    pub unsafe fn from_foreign_owned(
        ptr: NonNull<T>,
        len: usize,
        keepalive: Arc<dyn Any + Send + Sync>,
        owner: AllocationOwner,
        workspace: &AdmittedWorkspace,
    ) -> Result<Self> {
        let header = workspace
            .with_role("borrowed buffer owner")
            .reserve(1, ForeignAllocation::HEADER_BYTES)?
            .into_owner(ForeignAllocation::HEADER_BYTES)?;
        let bytes = owner.bytes();
        Ok(Buffer::with(
            ptr,
            len,
            Owner::Foreign(Arc::new(ForeignAllocation {
                guard: keepalive,
                charge: StorageCharge::owned(owner),
                bytes,
                header_charge: StorageCharge::owned(header),
            })),
            UNKNOWN,
        ))
    }

    /// Move a uniquely owned buffer into an `AdmittedVec<T>` preserving its
    /// `AllocationOwner`, or allocate and copy a shared buffer on `workspace`.
    pub fn into_admitted_vec(
        self,
        workspace: &AdmittedWorkspace,
    ) -> Result<AdmittedVec<T>>
    where
        T: Clone,
    {
        let mut out = workspace.vec(self.len())?;
        out.try_extend_from_slice(self.as_slice(), workspace)?;
        Ok(out)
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
        if owner.charge.is_attached() {
            return Ok(None);
        }
        let Some(slice) = self.as_slice().get(start..end) else {
            return Ok(None);
        };
        let ptr = NonNull::new(slice.as_ptr() as *mut T).unwrap_or(NonNull::dangling());
        let len = slice.len();
        let bytes = (len as u128).saturating_mul(size_of::<T>() as u128);
        let header = scope
            .workspace("borrowed buffer owner")
            .reserve(1, ForeignAllocation::HEADER_BYTES)?
            .into_owner(ForeignAllocation::HEADER_BYTES)?;
        let out = Buffer::with(
            ptr,
            len,
            Owner::Foreign(Arc::new(ForeignAllocation {
                guard: Arc::clone(&owner.guard),
                charge: StorageCharge::default(),
                bytes,
                header_charge: StorageCharge::owned(header),
            })),
            if self.nan_state() == NO_NAN { NO_NAN } else { UNKNOWN },
        );
        out.set_input_state(self.subrange_input_state());
        Ok(Some(out))
    }

    pub(crate) fn admit_storage_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        match &self.owner {
            Owner::Shared(shared) => {
                let Some(allocation) = shared.ensure_header(self.ptr, self.len) else {
                    return Ok(());
                };
                allocation.header_charge.admit(
                    scope,
                    1,
                    Self::VEC_OWNER_BYTES as u128,
                    "buffer owner",
                )?;
                allocation
                    .values_charge
                    .admit(scope, self.len, self.allocated_bytes(), "buffer values")
            }
            Owner::Foreign(owner) => {
                owner.header_charge.admit(
                    scope,
                    1,
                    ForeignAllocation::HEADER_BYTES,
                    "borrowed buffer owner",
                )
            }
        }
    }
}

impl<T: Element + Send + Sync + 'static> Buffer<T> {
    pub(crate) fn admitted_slab(
        values: AdmittedVec<T>,
        scope: &mut BudgetScope<'_>,
    ) -> Result<impl Fn(std::ops::Range<usize>, bool, Option<InputFact>) -> Option<Self> + use<T>>
    {
        let (values, owner) = values.into_parts();
        let bytes = owner.bytes();
        let header_bytes =
            ForeignAllocation::HEADER_BYTES + (size_of::<Vec<T>>() + 2 * size_of::<usize>()) as u128;
        let header = scope
            .workspace("float slab owner")
            .reserve(1, header_bytes)?
            .into_owner(header_bytes)?;
        let values = Arc::new(values);
        let allocation = Arc::new(ForeignAllocation {
            guard: values.clone(),
            charge: StorageCharge::owned(owner),
            bytes,
            header_charge: StorageCharge::owned(header),
        });
        Ok(move |range: std::ops::Range<usize>, nan_free: bool, input: Option<InputFact>| {
            let values = values.as_slice().get(range)?;
            let ptr = NonNull::from(values).cast::<T>();
            let buffer = Self::with(
                ptr,
                values.len(),
                Owner::Foreign(allocation.clone()),
                IMMUTABLE_UNKNOWN,
            );
            let absence = input.and_then(InputFact::subrange);
            if nan_free || absence.is_some() {
                buffer.set_nan_state(NO_NAN);
            }
            if let Some(fact) = absence {
                buffer.set_input_state(fact as u8);
            }
            Some(buffer)
        })
    }
}
