//! Public Arrow C-Data facade for a `Column`.
//!
//! All low-level C-ABI validation lives in [`crate::c_abi`]; this module only
//! exposes the public C-Data entry points and re-exports [`ArrowInput`].

use arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
use arrow_schema::Field;
use volas_core::budget::{BudgetArg, MemoryBudget};
use volas_core::{Column, Result};

pub use crate::import::ArrowInput;

/// Export owned C Data handles with the standalone host budget.
pub fn column_to_c_data(column: &Column) -> Result<(FFI_ArrowArray, FFI_ArrowSchema)> {
    let mut budget = MemoryBudget::try_tracked()?;
    column_to_c_data_in(column, &mut budget)
}

/// Export owned C Data handles whose allocations stay funded through release.
pub fn column_to_c_data_in(
    column: &Column,
    budget: &mut impl BudgetArg,
) -> Result<(FFI_ArrowArray, FFI_ArrowSchema)> {
    let ar7 = budget.ar7_budget();
    crate::export::export_column(column, &ar7)
}

/// Just the C-Data schema for a column (the `__arrow_c_schema__` half).
pub fn column_to_c_schema(col: &Column) -> Result<FFI_ArrowSchema> {
    let budget = MemoryBudget::try_tracked()?;
    let mut res = budget.try_reserve(0, "Arrow C schema")?;
    crate::export::funded_schema(
        &Field::new("", crate::export::arrow_type(col.dtype()), true),
        &mut res,
    )
}

#[cfg(test)]
pub(crate) unsafe fn column_from_c_capsules_with(
    array: *mut std::ffi::c_void,
    schema: *const std::ffi::c_void,
    options: crate::import::ImportOptions,
) -> Result<Column> {
    ArrowInput::from_c_capsules(array, schema)?.into_column(options)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "ffi/admission_tests.rs"]
mod admission_tests;
