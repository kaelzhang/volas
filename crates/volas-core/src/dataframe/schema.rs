//! Shared empty schema storage and AR7 frame-level owner/lease hooks for `DataFrame`.

use std::sync::OnceLock;

use crate::budget::{LeaseBag, MemoryBudget, OwnerDescriptor, OwnerId, TrackedHandle};
use crate::column::Column;
use crate::error::{Result, VolasError};

use super::funded_preflight::compute_schema_bytes;
use super::{DataFrame, SeededHashMap, StateShare};

struct EmptySchema {
    names: StateShare<Vec<String>>,
    directory: StateShare<SeededHashMap<String, usize>>,
}

fn empty_schema() -> &'static EmptySchema {
    static EMPTY: OnceLock<EmptySchema> = OnceLock::new();
    EMPTY.get_or_init(|| EmptySchema {
        names: StateShare::try_new(Vec::new(), "empty frame names")
            .expect("empty frame names"),
        directory: StateShare::try_new(SeededHashMap::default(), "empty frame directory")
            .expect("empty frame directory"),
    })
}

pub(super) type EmptySchemaParts = (
    StateShare<Vec<String>>,
    StateShare<SeededHashMap<String, usize>>,
);

pub(super) fn empty_schema_parts() -> EmptySchemaParts {
    let empty = empty_schema();
    (empty.names.clone(), empty.directory.clone())
}

fn push_owner(out: &mut Vec<OwnerDescriptor>, desc: OwnerDescriptor) -> Result<()> {
    out.try_reserve(1)
        .map_err(|_| VolasError::allocator_failure(1, "frame owner descriptors"))?;
    out.push(desc);
    Ok(())
}

impl DataFrame {
    /// Layout-free byte sum of `names` and `name_to_idx` storage capacity.
    #[doc(hidden)]
    pub fn schema_storage_bytes(&self) -> u64 {
        compute_schema_bytes(self.names.get(), self.name_to_idx.get())
    }

    /// Visit ONLY this frame's own chargeable owner IDs (`columns` Vec and schema),
    /// excluding index and column backing owners (which attach their own leases).
    fn for_each_frame_owner_id(&self, mut f: impl FnMut(OwnerId) -> Result<()>) -> Result<()> {
        if self.columns.capacity() > 0 {
            f(self.columns_owner_id)?;
        }
        if let Some(id) = self.schema_hold.as_ref().map(TrackedHandle::owner_id) {
            f(id)?;
        } else if self.schema_storage_bytes() > 0 {
            f(self.names.owner_id())?;
        }
        Ok(())
    }

    /// Collect AR7 owner descriptors for this frame's own metadata (`columns` Vec and schema),
    /// excluding index and column backing owners.
    pub(super) fn collect_frame_meta_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        let cols_bytes = (self.columns.capacity() as u128)
            .saturating_mul(std::mem::size_of::<Column>() as u128)
            .min(u64::MAX as u128) as u64;
        if cols_bytes > 0 {
            push_owner(
                out,
                OwnerDescriptor::from_hold(
                    self.columns_owner_id,
                    &self.columns_hold,
                    cols_bytes,
                ),
            )?;
        }
        if let Some(handle) = &self.schema_hold {
            push_owner(out, handle.descriptor())?;
        } else {
            let schema_bytes = self.schema_storage_bytes();
            if schema_bytes > 0 {
                push_owner(
                    out,
                    OwnerDescriptor {
                        owner_id: self.names.owner_id(),
                        ledger_id: None,
                        chargeable_bytes: schema_bytes,
                        excluded: false,
                    },
                )?;
            }
        }
        Ok(())
    }

    /// Collect AR7 owner descriptors for `columns` capacity, schema, index, and every column.
    #[doc(hidden)]
    pub fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        self.collect_frame_meta_owners(out)?;
        self.index.collect_owners(out)?;
        for col in &self.columns {
            col.collect_owners(out)?;
        }
        Ok(())
    }

    /// Total distinct chargeable storage bytes across this frame's owners.
    #[doc(hidden)]
    pub fn admit_storage_bytes(&self) -> u128 {
        let mut owners = Vec::new();
        if self.collect_owners(&mut owners).is_err() {
            return 0;
        }
        owners.retain(|o| !o.excluded);
        owners.sort_unstable_by_key(|o| o.owner_id);
        owners.dedup_by_key(|o| o.owner_id);
        owners.iter().map(|o| u128::from(o.chargeable_bytes)).sum()
    }

    /// Attach cross-ledger serving leases onto frame, index, and every column (AR7 §4.3).
    pub(crate) fn attach_leases(&mut self, leases: &LeaseBag) -> Result<()> {
        if leases.is_empty() {
            return Ok(());
        }
        let mut next = self.leases.clone();
        self.for_each_frame_owner_id(|id| next.attach_for_owner(id, leases))?;
        self.leases = next;
        self.index.attach_leases(leases)?;
        for col in &mut self.columns {
            col.attach_leases(leases)?;
        }
        Ok(())
    }

    /// Admit all backing owners of this frame onto `serving`.
    #[doc(hidden)]
    pub fn admit_on(&mut self, serving: &MemoryBudget, role: &'static str) -> Result<()> {
        let mut owners = Vec::new();
        self.collect_owners(&mut owners)?;
        let bag = LeaseBag::admit_owners(owners, serving, role)?;
        self.attach_leases(&bag)
    }

    /// Replace serving leases on `ledger_id` across frame, index, and columns.
    #[doc(hidden)]
    pub fn replace_leases_for_ledger(
        &mut self,
        ledger_id: usize,
        replacement: LeaseBag,
    ) -> Result<()> {
        let mut filtered = LeaseBag::empty();
        if !replacement.is_empty() {
            self.for_each_frame_owner_id(|id| filtered.attach_for_owner(id, &replacement))?;
        }
        self.leases.replace_for_ledger(ledger_id, filtered)?;
        self.index
            .replace_leases_for_ledger(ledger_id, replacement.clone())?;
        for col in &mut self.columns {
            col.replace_leases_for_ledger(ledger_id, replacement.clone())?;
        }
        Ok(())
    }

    #[doc(hidden)]
    #[inline]
    pub fn leases(&self) -> &LeaseBag {
        &self.leases
    }
}
