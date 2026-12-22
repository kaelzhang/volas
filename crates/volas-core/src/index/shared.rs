use std::ops::Deref;

use super::Index;
use crate::budget::{LeaseBag, MemoryBudget, OwnerDescriptor, RefSlot, StateShare};
use crate::{Result, VolasError};

/// A shared index backed by [`StateShare`] with fallible allocation.
#[derive(Clone)]
pub struct SharedIndex {
    cell: StateShare<Index>,
    leases: LeaseBag,
}

impl SharedIndex {
    #[doc(hidden)]
    pub const BYTES: u128 = StateShare::<Index>::allocation_bytes();

    /// Allocate an index holder and return a memory error on allocation refusal.
    pub fn try_new(index: Index) -> Result<Self> {
        Ok(Self {
            cell: StateShare::try_new(index, "frame shared index")?,
            leases: LeaseBag::empty(),
        })
    }

    /// Fallibly wrap `index` in a [`SharedIndex`] for AR7 paths (zero extra
    /// bookkeeping charge under M20; name is carried by `IndexName::Held`).
    #[doc(hidden)]
    pub fn try_new_funded(index: Index) -> Result<Self> {
        let slot = RefSlot::try_alloc((), "frame shared index")
            .map_err(|_| VolasError::allocator_failure(1, "frame shared index"))?;
        Ok(Self {
            cell: StateShare::from_ref_handle(slot.init(index)),
            leases: LeaseBag::empty(),
        })
    }

    /// Replace the inner [`Index`] in place when exclusive, or fallibly allocate
    /// a fresh shared cell when other views hold a clone.
    pub(crate) fn replace_funded(&mut self, new_index: Index) -> Result<()> {
        if let Some(index) = self.cell.get_mut() {
            *index = new_index;
            self.leases = LeaseBag::empty();
        } else {
            *self = Self::try_new_funded(new_index)?;
        }
        Ok(())
    }

    /// Collect AR7 owner descriptors for this shared index.
    #[doc(hidden)]
    pub fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        self.cell.collect_owners(out)
    }

    /// Attach cross-ledger serving leases belonging to this shared index's
    /// backing owners (label buffers, held name, named TZ rules).
    pub(crate) fn attach_leases(&mut self, leases: &LeaseBag) -> Result<()> {
        if leases.is_empty() {
            return Ok(());
        }
        self.cell
            .for_each_owner_id(|id| self.leases.attach_for_owner(id, leases))
    }

    /// Returns `true` if every chargeable backing owner of this shared index is
    /// already admitted onto `serving` without performing any heap allocations.
    #[inline]
    pub(crate) fn is_admitted_on(&self, serving: &MemoryBudget) -> bool {
        self.cell.is_admitted_on_with_bag(serving, &self.leases)
    }

    /// Admit this shared index's backing owners onto `serving`.
    #[doc(hidden)]
    pub fn admit_on(&mut self, serving: &MemoryBudget, role: &'static str) -> Result<()> {
        if self.is_admitted_on(serving) {
            return Ok(());
        }
        let mut owners = Vec::new();
        self.collect_owners(&mut owners)?;
        let bag = LeaseBag::admit_owners(owners, serving, role)?;
        self.leases.merge_from(&bag)
    }

    /// Replace serving leases on `ledger_id` for this shared index's backing owners.
    pub(crate) fn replace_leases_for_ledger(
        &mut self,
        ledger_id: usize,
        replacement: LeaseBag,
    ) -> Result<()> {
        let mut filtered = LeaseBag::empty();
        if !replacement.is_empty() {
            self.cell
                .for_each_owner_id(|id| filtered.attach_for_owner(id, &replacement))?;
        }
        if self.cell.has_leases_for_ledger_or_dead(ledger_id) {
            if let Some(index) = self.cell.get_mut() {
                index.replace_leases_for_ledger(ledger_id, &filtered)?;
            } else {
                let mut cloned = self.cell.get().clone();
                cloned.replace_leases_for_ledger(ledger_id, &filtered)?;
                let slot = RefSlot::try_alloc((), "frame shared index")
                    .map_err(|_| VolasError::allocator_failure(1, "frame shared index"))?;
                self.cell = StateShare::from_ref_handle(slot.init(cloned));
            }
        }
        self.leases.replace_for_ledger(ledger_id, filtered)
    }

    #[doc(hidden)]
    #[inline]
    pub fn leases(&self) -> &LeaseBag {
        &self.leases
    }

    pub fn ptr_eq(&self, other: &Self) -> bool {
        self.cell.ptr_eq(&other.cell)
    }

    pub(crate) fn get_mut(&mut self) -> Option<&mut Index> {
        self.cell.get_mut()
    }
}

impl std::fmt::Debug for SharedIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_ref().fmt(f)
    }
}

impl PartialEq for SharedIndex {
    fn eq(&self, other: &Self) -> bool {
        self.as_ref() == other.as_ref()
    }
}

impl AsRef<Index> for SharedIndex {
    fn as_ref(&self) -> &Index {
        self.cell.get()
    }
}

impl Deref for SharedIndex {
    type Target = Index;

    fn deref(&self) -> &Index {
        self.as_ref()
    }
}
