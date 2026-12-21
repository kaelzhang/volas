//! Funding and construction of a frame's shared physical names and lookup.

use super::{DataFrame, SeededHashMap, SharedIndex, StateShare};
use crate::buffer::{OwnerVisit, StorageCharge};
use crate::materialization::{
    reservation_error, state::share_bytes, AdmittedString, AdmittedVec, AllocLayout as _,
    AllocationOwner, BudgetScope, HashMapLayout, VecLayout,
};
use crate::{Column, MemoryBudget, Result, VolasError};
use std::sync::{Arc, OnceLock};

fn try_clone_str(name: &str, role: &str) -> Result<String> {
    let mut out = String::new();
    out.try_reserve_exact(name.len())
        .map_err(|_| reservation_error(name.len(), role))?;
    out.push_str(name);
    Ok(out)
}

struct EmptySchema {
    names: StateShare<Vec<String>>,
    directory: StateShare<SeededHashMap<String, usize>>,
    charge: Arc<SchemaCharges>,
}

fn empty_schema() -> &'static EmptySchema {
    static EMPTY: OnceLock<EmptySchema> = OnceLock::new();
    EMPTY.get_or_init(|| EmptySchema {
        names: StateShare::try_new(Vec::new(), "empty frame names")
            .expect("empty frame names"),
        directory: StateShare::try_new(SeededHashMap::default(), "empty frame directory")
            .expect("empty frame directory"),
        charge: Arc::new(SchemaCharges {
            names_vec: StorageCharge::default(),
            names: StorageCharge::default(),
            name_owners: Vec::new(),
            directory: StorageCharge::default(),
        }),
    })
}

pub(super) type EmptySchemaParts = (
    StateShare<Vec<String>>,
    StateShare<SeededHashMap<String, usize>>,
    Arc<SchemaCharges>,
);

pub(super) fn empty_schema_parts() -> EmptySchemaParts {
    let empty = empty_schema();
    (
        empty.names.clone(),
        empty.directory.clone(),
        Arc::clone(&empty.charge),
    )
}

pub(super) fn empty_schema_charge() -> Arc<SchemaCharges> {
    Arc::clone(&empty_schema().charge)
}

#[derive(Debug)]
pub(super) struct SchemaCharges {
    names_vec: StorageCharge,
    names: StorageCharge,
    name_owners: Vec<AllocationOwner>,
    directory: StorageCharge,
}

pub(super) struct FrameNames {
    pub(super) values: Vec<String>,
    vec_charge: StorageCharge,
    charge: StorageCharge,
    name_owners: Vec<AllocationOwner>,
}

impl FrameNames {
    pub(super) fn owned(values: Vec<String>) -> Self {
        Self {
            values,
            vec_charge: StorageCharge::default(),
            charge: StorageCharge::default(),
            name_owners: Vec::new(),
        }
    }

    pub(super) fn from_admitted(values: AdmittedVec<String>) -> Self {
        let (values, owner) = values.into_parts();
        Self {
            values,
            vec_charge: StorageCharge::owned(owner),
            charge: StorageCharge::default(),
            name_owners: Vec::new(),
        }
    }

    pub(super) fn from_funded(
        names: AdmittedVec<AdmittedString>,
        scope: &mut BudgetScope<'_>,
    ) -> Result<Self> {
        let len = names.len();
        let mut sink = scope.sink("frame column names");
        let mut values = sink.vec::<String>(len)?;
        let mut owners = Vec::new();
        owners
            .try_reserve_exact(len)
            .map_err(|_| reservation_error(len, "frame column names"))?;
        let (admitted_vec, _input_vec_owner) = names.into_parts();
        for name in admitted_vec {
            let (text, owner) = name.into_parts();
            values.push_reserved(text);
            owners.push(owner);
        }
        let share_res = sink.reserve(1, share_bytes::<Vec<String>>() as u128)?;
        let share_owner = share_res.into_owner(share_bytes::<Vec<String>>() as u128)?;
        drop(sink);
        let (values, vec_owner) = values.into_parts();
        Ok(Self {
            values,
            vec_charge: StorageCharge::owned(vec_owner),
            charge: StorageCharge::owned(share_owner),
            name_owners: owners,
        })
    }

    fn vec_bytes(values: &Vec<String>) -> u128 {
        values.capacity() as u128 * size_of::<String>() as u128
    }

    fn payload_bytes(values: &[String], transferred: bool) -> u128 {
        if transferred {
            share_bytes::<Vec<String>>() as u128
        } else {
            values.iter().map(|name| name.capacity() as u128).sum::<u128>()
                + share_bytes::<Vec<String>>() as u128
        }
    }
}

fn directory_bytes(capacity: usize, keys: u128) -> u128 {
    HashMapLayout::<String, usize>::new(capacity)
        .exact_bytes()
        .unwrap_or(u128::MAX)
        .saturating_add(keys)
        .saturating_add(share_bytes::<SeededHashMap<String, usize>>() as u128)
        .saturating_add((size_of::<SchemaCharges>() + 2 * size_of::<usize>()) as u128)
}

impl DataFrame {
    /// Physical schema storage bytes charged by [`DataFrame::from_admitted_parts`]
    /// for `width` columns whose names total `name_text_bytes` UTF-8 bytes.
    #[doc(hidden)]
    pub fn schema_storage_bytes(width: usize, name_text_bytes: u128) -> u128 {
        if width == 0 {
            return 0;
        }
        VecLayout::<String>::new(width)
            .exact_bytes()
            .unwrap_or(u128::MAX)
            .saturating_add(name_text_bytes)
            .saturating_add(share_bytes::<Vec<String>>() as u128)
            .saturating_add(directory_bytes(width, name_text_bytes))
    }

    pub(super) fn visit_schema_owners(&self, f: &mut impl FnMut(OwnerVisit<'_>)) {
        if self.width() == 0 {
            return;
        }
        let keys = self
            .name_to_idx
            .keys()
            .map(|name| name.capacity() as u128)
            .sum();
        f(OwnerVisit::StorageCharge {
            charge: &self.schema_charge.names_vec,
            count: self.width(),
            bytes: FrameNames::vec_bytes(self.names.get()),
            role: "frame column names",
        });
        let transferred = !self.schema_charge.name_owners.is_empty();
        f(OwnerVisit::StorageCharge {
            charge: &self.schema_charge.names,
            count: self.width(),
            bytes: FrameNames::payload_bytes(self.names.get(), transferred),
            role: "frame column names",
        });
        for owner in &self.schema_charge.name_owners {
            f(OwnerVisit::Owner {
                owner,
                count: 1,
                fallback_bytes: 0,
                role: "frame column names",
            });
        }
        f(OwnerVisit::StorageCharge {
            charge: &self.schema_charge.directory,
            count: self.width(),
            bytes: directory_bytes(self.name_to_idx.capacity(), keys),
            role: "frame schema directory",
        });
    }

    pub(super) fn admit_schema_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        let mut res = Ok(());
        self.visit_schema_owners(&mut |visit| {
            if res.is_ok() {
                res = visit.admit_in(scope);
            }
        });
        res
    }

    pub(super) fn fund_names<'a>(
        width: usize,
        names: impl Iterator<Item = &'a str> + Clone,
        scope: &mut BudgetScope<'_>,
    ) -> Result<FrameNames> {
        let mut sink = scope.sink("frame column names");
        let mut copied = sink.vec(width)?;
        let bytes = names.clone().map(|name| name.len() as u128).sum::<u128>()
            + share_bytes::<Vec<String>>() as u128;
        let reservation = sink.reserve(width, bytes)?;
        for name in names {
            copied.try_push(try_clone_str(name, "frame column names")?, &mut sink)?;
        }
        let (values, vec_owner) = copied.into_parts();
        let owner = reservation.into_owner(FrameNames::payload_bytes(&values, false))?;
        Ok(FrameNames {
            values,
            vec_charge: StorageCharge::owned(vec_owner),
            charge: StorageCharge::owned(owner),
            name_owners: Vec::new(),
        })
    }

    pub(super) fn validate_schema_names<'a>(
        names: impl ExactSizeIterator<Item = &'a str>,
        mut check_name: impl FnMut(&str) -> Result<()>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("frame schema names");
            let mut seen = sink.hash_set::<&str, crate::SeededHashBuilder>(0)?;
            for name in names {
                check_name(name)?;
                if !seen.try_insert(name, &mut sink)? {
                    return Err(VolasError::Value(format!(
                        "duplicate column name \"{name}\""
                    )));
                }
            }
        }
        scope.commit();
        Ok(())
    }

    pub(super) fn assemble_schema(
        names: FrameNames,
        columns: Vec<Column>,
        index: SharedIndex,
        height: usize,
        scope: &mut BudgetScope<'_>,
    ) -> Result<Self> {
        let FrameNames {
            values: names,
            vec_charge,
            charge,
            name_owners,
        } = names;
        if names.is_empty() && columns.is_empty() {
            let empty = empty_schema();
            let result = Self {
                names: empty.names.clone(),
                columns,
                name_to_idx: empty.directory.clone(),
                index,
                height,
                columns_charge: StorageCharge::default(),
                schema_charge: Arc::clone(&empty.charge),
                serving_leases: crate::ServingLeases::default(),
                ar7_columns_hold: crate::budget::MemoryHold::empty(),
                ar7_schema_hold: None,
                ar7_leases: crate::budget::LeaseBag::empty(),
            };
            result.admit_storage_in(scope)?;
            return Ok(result);
        }
        let transferred = !name_owners.is_empty();
        vec_charge.admit(
            scope,
            names.len(),
            FrameNames::vec_bytes(&names),
            "frame column names",
        )?;
        charge.admit(
            scope,
            names.len(),
            FrameNames::payload_bytes(&names, transferred),
            "frame column names",
        )?;
        for owner in &name_owners {
            owner.admit_in(scope)?;
        }
        let keys = names.iter().map(|name| name.len() as u128).sum();
        let reservation = {
            let mut sink = scope.sink("frame schema directory");
            sink.reserve(names.len(), directory_bytes(names.len(), keys))?
        };
        let mut directory = SeededHashMap::default();
        directory
            .try_reserve(names.len())
            .map_err(|_| reservation_error(names.len(), "frame schema directory"))?;
        for (i, name) in names.iter().enumerate() {
            directory.insert(try_clone_str(name, "frame schema key bytes")?, i);
        }
        let keys = directory.keys().map(|key| key.capacity() as u128).sum();
        let owner = reservation.into_owner(directory_bytes(directory.capacity(), keys))?;
        let names = StateShare::try_new(names, "frame shared names")?;
        let name_to_idx = StateShare::try_new(directory, "frame shared name directory")?;
        let result = Self {
            names,
            columns,
            name_to_idx,
            index,
            height,
            columns_charge: StorageCharge::default(),
            schema_charge: Arc::new(SchemaCharges {
                names_vec: vec_charge,
                names: charge,
                name_owners,
                directory: StorageCharge::owned(owner),
            }),
            serving_leases: crate::ServingLeases::default(),
            ar7_columns_hold: crate::budget::MemoryHold::empty(),
            ar7_schema_hold: None,
            ar7_leases: crate::budget::LeaseBag::empty(),
        };
        #[cfg(debug_assertions)]
        result.debug_check();
        Ok(result)
    }
}
