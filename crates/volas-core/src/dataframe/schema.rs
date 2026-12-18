//! Funding and construction of a frame's shared physical names and lookup.

use super::{DataFrame, SeededHashMap, SharedIndex, StateShare};
use crate::buffer::StorageCharge;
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
    crate::materialization::hashmap_table_bytes::<String, usize>(capacity) + keys
        + share_bytes::<SeededHashMap<String, usize>>() as u128
        + (size_of::<SchemaCharges>() + 2 * size_of::<usize>()) as u128
}

impl DataFrame {
    pub(super) fn schema_admit_bytes(&self) -> u128 {
        if self.width() == 0 {
            return 0;
        }
        let keys = self.name_to_idx.keys().map(|name| name.capacity() as u128).sum();
        FrameNames::vec_bytes(self.names.get())
            .saturating_add(FrameNames::payload_bytes(self.names.get()))
            .saturating_add(directory_bytes(self.name_to_idx.capacity(), keys))
    }

    pub(super) fn admit_schema_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        if self.width() == 0 {
            return Ok(());
        }
        let keys = self.name_to_idx.keys().map(|name| name.capacity() as u128).sum();
        self.schema_charge.names_vec.admit(
            scope, self.width(), FrameNames::vec_bytes(self.names.get()), "frame column names",
        )?;
        self.schema_charge.names.admit(
            scope, self.width(), FrameNames::payload_bytes(self.names.get()), "frame column names",
        )?;
        self.schema_charge.directory.admit(
            scope, self.width(), directory_bytes(self.name_to_idx.capacity(), keys), "frame schema directory",
        )
    }

    pub(super) fn fund_names<'a>(
        width: usize, names: impl Iterator<Item = &'a str> + Clone, scope: &mut BudgetScope<'_>,
    ) -> Result<FrameNames> {
        let workspace = scope.workspace("frame column names");
        let mut copied = workspace.vec(width)?;
        let bytes = names.clone().map(|name| name.len() as u128).sum::<u128>()
            + share_bytes::<Vec<String>>() as u128;
        let reservation = workspace.reserve(width, bytes)?;
        for name in names {
            copied.try_push(Self::copy_name(name)?, &workspace)?;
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
        let budget = MemoryBudget::host_default();
        let ws = budget.workspace("frame schema key bytes");
        let mut key = ws.string(name.len())?;
        key.try_push_str(name, &ws)?;
        Ok(key.into_parts().0)
    }

    pub(super) fn validate_schema_names<'a>(
        names: impl ExactSizeIterator<Item = &'a str>,
        mut check_name: impl FnMut(&str) -> Result<()>,
        budget: &MemoryBudget,
    ) -> Result<()> {
        let ws = budget.workspace("frame schema names");
        let mut seen = ws.hash_set::<&str>(0)?;
        for name in names {
            check_name(name)?;
            if !seen.try_insert(name, &ws)? {
                return Err(VolasError::Value(format!("duplicate column name \"{name}\"")));
            }
        }
        Ok(())
    }

    pub(super) fn assemble_schema(
        names: FrameNames, columns: Vec<Column>, index: SharedIndex, height: usize,
        scope: &mut BudgetScope<'_>,
    ) -> Result<Self> {
        let FrameNames { values: names, vec_charge, charge } = names;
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
            };
            result.admit_storage_in(scope)?;
            return Ok(result);
        }
        vec_charge.admit(scope, names.len(), FrameNames::vec_bytes(&names), "frame column names")?;
        charge.admit(scope, names.len(), FrameNames::payload_bytes(&names), "frame column names")?;
        let keys = names.iter().map(|name| name.len() as u128).sum();
        let workspace = scope.workspace("frame schema directory");
        let reservation = workspace.reserve(names.len(), directory_bytes(names.len(), keys))?;
        let mut directory = SeededHashMap::default();
        directory.try_reserve(names.len())
            .map_err(|_| reservation_error(names.len(), "frame schema directory"))?;
        for (i, name) in names.iter().enumerate() {
            directory.insert(Self::copy_name(name)?, i);
        }
        let keys = directory.keys().map(|key| key.capacity() as u128).sum();
        let owner = reservation.into_owner(directory_bytes(directory.capacity(), keys))?;
        let names = StateShare::try_new(names, "frame shared names")?;
        let name_to_idx = StateShare::try_new(directory, "frame shared name directory")?;
        let result = Self {
            names, columns, name_to_idx, index, height,
            columns_charge: StorageCharge::default(),
            schema_charge: Arc::new(SchemaCharges {
                names_vec: vec_charge,
                names: charge,
                directory: StorageCharge::owned(owner),
            }),
        };
        #[cfg(debug_assertions)]
        result.debug_check();
        Ok(result)
    }
}
