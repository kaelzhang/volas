use std::ops::Deref;

use super::Index;
use crate::buffer::StorageCharge;
use crate::materialization::AdmittedArc;
use crate::Result;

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

    pub(crate) fn try_new_in(index: Index, scope: &mut crate::BudgetScope<'_>) -> Result<Self> {
        let name_bytes = index
            .name
            .as_ref()
            .map_or(0, |name| name.capacity() as u128);
        let ws = scope.workspace("frame shared index");
        let name_charge = if name_bytes > 0 {
            let reservation = ws.reserve(1, name_bytes)?;
            let owner = reservation.publish_from_scope(scope, name_bytes)?;
            StorageCharge::owned(owner)
        } else {
            StorageCharge::default()
        };
        let cell = IndexCell { index, name_charge };
        Ok(Self(AdmittedArc::try_new(cell, &ws)?))
    }

    pub(crate) fn try_new_in_batch(
        index: Index,
        batch: &mut crate::materialization::AdmittedBatch,
    ) -> Result<Self> {
        let name_bytes = index
            .name
            .as_ref()
            .map_or(0, |name| name.capacity() as u128);
        let name_charge = if name_bytes > 0 {
            let owner = batch.carve_owner(1, name_bytes, "frame shared index")?;
            StorageCharge::owned(owner)
        } else {
            StorageCharge::default()
        };
        let cell = IndexCell { index, name_charge };
        Ok(Self(batch.take_arc(cell, "frame shared index")?))
    }

    pub(crate) fn admit_storage_in(&self, scope: &mut crate::BudgetScope<'_>) -> Result<()> {
        self.0.owner().admit_in(scope)?;
        let name_bytes = self
            .0
            .index
            .name
            .as_ref()
            .map_or(0, |name| name.capacity() as u128);
        self.0
            .name_charge
            .admit(scope, 1, name_bytes, "frame shared index")?;
        self.0.index.admit_storage_in(scope)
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
