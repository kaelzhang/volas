//! Validated Arrow import schema classification.

use arrow_array::ffi::FFI_ArrowSchema;
use arrow_schema::DataType;
use volas_core::{DType, Result};

use crate::c_abi::{check_schema, SchemaKind};

/// The imported dtype and the leaf properties needed for comparison probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnSchema {
    dtype: volas_core::DType,
    untyped_null: bool,
    uint64: bool,
}

impl ColumnSchema {
    /// Classify an Arrow C-Data schema by the same validated leaf rule as import.
    ///
    /// # Safety
    /// A non-null, aligned and unreleased pointer must address a live Arrow
    /// C-Data schema with valid format, child and dictionary pointers.
    pub unsafe fn from_c_schema(schema: *const FFI_ArrowSchema) -> Result<Self> {
        if check_schema(schema)? != SchemaKind::Column {
            return Err(volas_core::VolasError::UnsupportedDType(
                "unsupported Arrow column format \"+s\"".into(),
            ));
        }
        let dtype = DataType::try_from(&*schema).map_err(crate::arrow_error)?;
        let leaf = crate::rows::dtype(&dtype);
        Ok(Self {
            dtype: crate::chunks::target_dtype(leaf)?,
            untyped_null: *leaf == DataType::Null,
            uint64: *leaf == DataType::UInt64,
        })
    }

    /// The imported volas dtype.
    pub fn dtype(self) -> DType {
        self.dtype
    }

    /// Whether the schema has an untyped Null leaf.
    pub fn is_untyped_null(self) -> bool {
        self.untyped_null
    }

    /// Whether the schema has an unsigned 64-bit leaf.
    pub fn is_uint64(self) -> bool {
        self.uint64
    }
}
