use std::ops::Deref;

use super::Index;
use crate::budget::{LeaseBag, MemoryBudget as Ar7Budget, OwnerDescriptor, RefSlot};
use crate::buffer::{OwnerVisit, StorageCharge};
use crate::materialization::{AdmittedArc, AllocSink, AllocationOwner};
use crate::{MemoryBudget, Result, VolasError};

struct IndexCell {
    index: Index,
    name_charge: StorageCharge,
}

/// A shared index backed by [`AdmittedArc`] with fallible allocation.
#[derive(Clone)]
pub struct SharedIndex {
    cell: AdmittedArc<IndexCell>,
    leases: LeaseBag,
}

impl SharedIndex {
    #[doc(hidden)]
    pub const BYTES: u128 = AdmittedArc::<IndexCell>::allocation_bytes();

    /// Allocate an index holder and return a memory error on allocation refusal.
    pub fn try_new(index: Index) -> Result<Self> {
        let cell = IndexCell {
            index,
            name_charge: StorageCharge::default(),
        };
        Ok(Self {
            cell: AdmittedArc::try_new_untracked(cell, "frame shared index")?,
            leases: LeaseBag::empty(),
        })
    }

    /// Fallibly wrap `index` in a [`SharedIndex`] for AR7 paths (zero extra
    /// bookkeeping charge under M20; name is carried by `IndexName::Held`).
    #[doc(hidden)]
    pub fn try_new_funded(index: Index) -> Result<Self> {
        let cell = IndexCell {
            index,
            name_charge: StorageCharge::default(),
        };
        let slot = RefSlot::try_alloc(
            AllocationOwner::untracked_with_bytes(Self::BYTES, "frame shared index"),
            "frame shared index",
        )
        .map_err(|_| VolasError::allocator_failure(1, "frame shared index"))?;
        Ok(Self {
            cell: AdmittedArc::from_ref_handle(slot.init(cell)),
            leases: LeaseBag::empty(),
        })
    }

    /// Replace the inner [`Index`] in place when exclusive, or fallibly allocate
    /// a fresh shared cell when other views hold a clone.
    #[doc(hidden)]
    pub fn replace_funded(&mut self, new_index: Index) -> Result<()> {
        if let Some(cell) = AdmittedArc::get_mut(&mut self.cell) {
            cell.index = new_index;
            cell.name_charge = StorageCharge::default();
            self.leases = LeaseBag::empty();
        } else {
            *self = Self::try_new_funded(new_index)?;
        }
        Ok(())
    }

    /// Collect AR7 owner descriptors for this shared index.
    #[doc(hidden)]
    pub fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        self.cell.index.collect_owners(out)
    }

    /// Attach cross-ledger serving leases belonging to this shared index's
    /// backing owners (label buffers, held name, named TZ rules).
    #[doc(hidden)]
    pub fn attach_leases(&mut self, leases: &LeaseBag) -> Result<()> {
        if leases.is_empty() {
            return Ok(());
        }
        self.cell
            .index
            .for_each_owner_id(|id| self.leases.attach_for_owner(id, leases))
    }

    /// Admit this shared index's backing owners onto `serving`.
    #[doc(hidden)]
    pub fn admit_on(&mut self, serving: &Ar7Budget, role: &'static str) -> Result<()> {
        let mut owners = Vec::new();
        self.collect_owners(&mut owners)?;
        let bag = LeaseBag::admit_owners(owners, serving, role)?;
        self.leases.merge_from(&bag)
    }

    /// Replace serving leases on `ledger_id` for this shared index's backing owners.
    #[doc(hidden)]
    pub fn replace_leases_for_ledger(
        &mut self,
        ledger_id: usize,
        replacement: LeaseBag,
    ) -> Result<()> {
        let mut filtered = LeaseBag::empty();
        if !replacement.is_empty() {
            self.cell
                .index
                .for_each_owner_id(|id| filtered.attach_for_owner(id, &replacement))?;
        }
        self.leases.replace_for_ledger(ledger_id, filtered)
    }

    #[doc(hidden)]
    #[inline]
    pub fn leases(&self) -> &LeaseBag {
        &self.leases
    }

    pub(crate) fn try_new_in(index: Index, sink: &mut AllocSink<'_, '_>) -> Result<Self> {
        let name_bytes = index.plain_name_capacity();
        let mut idx_sink = sink.with_role("frame shared index");
        let name_charge = if name_bytes > 0 {
            let owner = idx_sink.carve_owner(1, name_bytes)?;
            StorageCharge::owned(owner)
        } else {
            StorageCharge::default()
        };
        let cell = IndexCell { index, name_charge };
        Ok(Self {
            cell: idx_sink.arc(cell)?,
            leases: LeaseBag::empty(),
        })
    }

    /// Replace the inner [`Index`] while updating its `name_charge` on `sink`
    /// (`V-02`). Reuses the `AdmittedArc` in place when exclusively owned, or
    /// allocates a fresh shared cell when other readers hold a clone.
    #[doc(hidden)]
    pub fn replace_in(&mut self, new_index: Index, sink: &mut AllocSink<'_, '_>) -> Result<()> {
        let name_bytes = new_index.plain_name_capacity();
        let mut idx_sink = sink.with_role("frame shared index");
        let name_charge = if name_bytes > 0 {
            let owner = idx_sink.carve_owner(1, name_bytes)?;
            StorageCharge::owned(owner)
        } else {
            StorageCharge::default()
        };
        if let Some(cell) = AdmittedArc::get_mut(&mut self.cell) {
            cell.index = new_index;
            cell.name_charge = name_charge;
        } else {
            let cell = IndexCell {
                index: new_index,
                name_charge,
            };
            self.cell = idx_sink.arc(cell)?;
        }
        Ok(())
    }

    pub fn try_new_in_budget(index: Index, budget: &mut MemoryBudget) -> Result<Self> {
        let mut scope = budget.scope();
        let out = {
            let mut sink = scope.sink("frame shared index");
            Self::try_new_in(index, &mut sink)?
        };
        scope.commit();
        Ok(out)
    }

    pub(crate) fn visit_owners(&self, f: &mut impl FnMut(OwnerVisit<'_>)) {
        f(OwnerVisit::Owner {
            owner: self.cell.owner(),
            count: 1,
            fallback_bytes: 0,
            role: "frame shared index",
        });
        let name_bytes = self.cell.index.plain_name_capacity();
        f(OwnerVisit::StorageCharge {
            charge: &self.cell.name_charge,
            count: 1,
            bytes: name_bytes,
            role: "frame shared index",
        });
        self.cell.index.visit_owners(f);
    }

    pub(crate) fn admit_storage_in(&self, scope: &mut crate::BudgetScope<'_>) -> Result<()> {
        let mut res = Ok(());
        self.visit_owners(&mut |visit| {
            if res.is_ok() {
                res = visit.admit_in(scope);
            }
        });
        res
    }

    pub fn ptr_eq(&self, other: &Self) -> bool {
        AdmittedArc::ptr_eq(&self.cell, &other.cell)
    }

    pub(crate) fn is_exclusive(&self) -> bool {
        AdmittedArc::strong_count(&self.cell) == 1
    }

    pub(crate) fn get_mut(&mut self) -> Option<&mut Index> {
        AdmittedArc::get_mut(&mut self.cell).map(|cell| &mut cell.index)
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
        &self.cell.index
    }
}

impl Deref for SharedIndex {
    type Target = Index;

    fn deref(&self) -> &Index {
        self.as_ref()
    }
}
