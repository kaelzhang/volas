use std::ops::Deref;

use super::Index;
use crate::buffer::{OwnerVisit, StorageCharge};
use crate::materialization::{AdmittedArc, AllocSink};
use crate::{MemoryBudget, Result};

struct IndexCell {
    index: Index,
    name_charge: StorageCharge,
}

/// A shared index backed by [`AdmittedArc`] with fallible allocation.
#[derive(Clone)]
pub struct SharedIndex(AdmittedArc<IndexCell>);

impl SharedIndex {
    #[doc(hidden)]
    pub const BYTES: u128 = AdmittedArc::<IndexCell>::allocation_bytes();

    /// Allocate an index holder and return a memory error on allocation refusal.
    pub fn try_new(index: Index) -> Result<Self> {
        let cell = IndexCell {
            index,
            name_charge: StorageCharge::default(),
        };
        Ok(Self(AdmittedArc::try_new_untracked(
            cell,
            "frame shared index",
        )?))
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
        Ok(Self(idx_sink.arc(cell)?))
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
        if let Some(cell) = AdmittedArc::get_mut(&mut self.0) {
            cell.index = new_index;
            cell.name_charge = name_charge;
        } else {
            let cell = IndexCell {
                index: new_index,
                name_charge,
            };
            self.0 = idx_sink.arc(cell)?;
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
            owner: self.0.owner(),
            count: 1,
            fallback_bytes: 0,
            role: "frame shared index",
        });
        let name_bytes = self.0.index.plain_name_capacity();
        f(OwnerVisit::StorageCharge {
            charge: &self.0.name_charge,
            count: 1,
            bytes: name_bytes,
            role: "frame shared index",
        });
        self.0.index.visit_owners(f);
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
        AdmittedArc::ptr_eq(&self.0, &other.0)
    }

    pub(crate) fn is_exclusive(&self) -> bool {
        AdmittedArc::strong_count(&self.0) == 1
    }

    pub(crate) fn get_mut(&mut self) -> Option<&mut Index> {
        AdmittedArc::get_mut(&mut self.0).map(|cell| &mut cell.index)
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
        &self.0.index
    }
}

impl Deref for SharedIndex {
    type Target = Index;

    fn deref(&self) -> &Index {
        self.as_ref()
    }
}
