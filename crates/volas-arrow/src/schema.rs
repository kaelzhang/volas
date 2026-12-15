//! Validated Arrow import schema classification.

use arrow_array::ffi::FFI_ArrowSchema;
use volas_core::{DType, Result, VolasError};

use crate::ffi::{check_schema, format_spec, live_schema, SchemaKind, SchemaNode};

/// The imported dtype and the leaf properties needed for comparison probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnSchema {
    dtype: volas_core::DType,
    untyped_null: bool,
    uint64: bool,
}

impl ColumnSchema {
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

/// Derive the target volas `DType` from an Arrow C-Data schema, enforcing the
/// same schema validation and Decimal128/256 rules as column import.
///
/// # Safety
/// `schema` is null or points to a live `ArrowSchema` struct (the producer's, which
/// this only reads); alignment and release status are validated before dereferencing.
/// Any non-null aligned live schema must conform to the Arrow C Data Interface
/// specification (valid NUL-terminated `format` strings and `children`/`dictionary`
/// pointers).
pub unsafe fn schema_dtype(schema: *const FFI_ArrowSchema) -> Result<volas_core::DType> {
    Ok(column_schema(schema)?.dtype())
}

pub(crate) unsafe fn column_schema(schema: *const FFI_ArrowSchema) -> Result<ColumnSchema> {
    check_schema(schema, SchemaKind::Column)?;
    let node = SchemaNode::read(live_schema(schema)?)?;
    let leaf = match node.dictionary {
        Some(values) => SchemaNode::read(values)?,
        None => node,
    };
    let dtype = format_spec(leaf.format.as_bytes())
        .and_then(|spec| spec.dtype)
        .ok_or_else(|| {
            VolasError::UnsupportedDType(format!(
                "unsupported Arrow column format {:?}",
                leaf.format
            ))
        })?;
    Ok(ColumnSchema { dtype, untyped_null: leaf.format == "n", uint64: leaf.format == "L" })
}
