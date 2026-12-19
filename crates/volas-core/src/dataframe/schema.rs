//! Funding and construction of a frame's shared physical names and lookup.

use super::{DataFrame, SeededHashMap, SharedIndex, StateShare};
use crate::buffer::{OwnerVisit, StorageCharge};
use crate::materialization::{reservation_error, state::share_bytes, AdmittedVec, BudgetScope};
use crate::{Column, MemoryBudget, Result, VolasError};
use std::sync::{Arc, OnceLock};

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
            directory: StorageCharge::default(),
        }),
    })
}

#[derive(Debug)]
pub(super) struct SchemaCharges {
    names_vec: StorageCharge,
    names: StorageCharge,
    directory: StorageCharge,
}

pub(super) struct FrameNames {
    pub(super) values: Vec<String>,
    vec_charge: StorageCharge,
    charge: StorageCharge,
}

impl FrameNames {
    pub(super) fn owned(values: Vec<String>) -> Self {
        Self {
            values,
            vec_charge: StorageCharge::default(),
            charge: StorageCharge::default(),
        }
    }

    pub(super) fn from_admitted(values: AdmittedVec<String>) -> Self {
        let (values, owner) = values.into_parts();
        Self {
            values,
            vec_charge: StorageCharge::owned(owner),
            charge: StorageCharge::default(),
        }
    }

    fn vec_bytes(values: &Vec<String>) -> u128 {
        values.capacity() as u128 * size_of::<String>() as u128
    }

    fn payload_bytes(values: &[String]) -> u128 {
        values.iter().map(|name| name.capacity() as u128).sum::<u128>()
            + share_bytes::<Vec<String>>() as u128
    }
}

fn directory_bytes(capacity: usize, keys: u128) -> u128 {
    crate::materialization::hashmap_table_bytes::<String, usize>(capacity)
        + keys
        + share_bytes::<SeededHashMap<String, usize>>() as u128
        + (size_of::<SchemaCharges>() + 2 * size_of::<usize>()) as u128
}

impl DataFrame {
    /// Physical schema storage bytes charged by [`DataFrame::from_admitted_parts`]
    /// for `width` columns whose names total `name_text_bytes` UTF-8 bytes.
    #[doc(hidden)]
    pub fn schema_storage_bytes(width: usize, name_text_bytes: u128) -> u128 {
        if width == 0 {
            return 0;
        }
        crate::materialization::vec_bytes::<String>(width)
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
        f(OwnerVisit::StorageCharge {
            charge: &self.schema_charge.names,
            count: self.width(),
            bytes: FrameNames::payload_bytes(self.names.get()),
            role: "frame column names",
        });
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
            copied.try_push(Self::copy_name(name)?, &mut sink)?;
        }
        let (values, vec_owner) = copied.into_parts();
        let owner = reservation.into_owner(FrameNames::payload_bytes(&values))?;
        Ok(FrameNames {
            values,
            vec_charge: StorageCharge::owned(vec_owner),
            charge: StorageCharge::owned(owner),
        })
    }

    pub(super) fn copy_name(name: &str) -> Result<String> {
        let mut budget = MemoryBudget::unbounded();
        let mut scope = budget.scope();
        let key = {
            let mut sink = scope.sink("frame schema key bytes");
            let mut key = sink.string(name.len())?;
            key.try_push_str(name, &mut sink)?;
            key
        };
        scope.commit();
        Ok(key.into_parts().0)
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
            };
            result.admit_storage_in(scope)?;
            return Ok(result);
        }
        vec_charge.admit(
            scope,
            names.len(),
            FrameNames::vec_bytes(&names),
            "frame column names",
        )?;
        charge.admit(
            scope,
            names.len(),
            FrameNames::payload_bytes(&names),
            "frame column names",
        )?;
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
            directory.insert(Self::copy_name(name)?, i);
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
                directory: StorageCharge::owned(owner),
            }),
            serving_leases: crate::ServingLeases::default(),
        };
        #[cfg(debug_assertions)]
        result.debug_check();
        Ok(result)
    }
}
