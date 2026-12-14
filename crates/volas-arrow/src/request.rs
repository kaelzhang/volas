//! A consumer's `requested_schema` (the Arrow PyCapsule Interface's schema request),
//! judged against what volas exports. The interface lets the producer return its
//! native schema when it cannot honour a request — "Conversion to this schema is
//! best-effort" — but "If the caller requests a schema that is not compatible with
//! the data, say requesting a schema with a different number of fields, the callee
//! should raise an exception", because the request "is only meant to negotiate between
//! different representations of the same data". volas always exports its native
//! types, so a request is only ever admitted (export natively) or refused here.
//!
//! A request is compatible with the data when it describes the same fields: for a
//! frame, a struct with one field per column, named as the columns in their order; for
//! a column (and each frame field), a flat Arrow type that represents the column's
//! values — any numeric type for a number column, `bool` for a bool column, any string
//! encoding for a `str` column, any timestamp for a datetime column, or a dictionary
//! (integer keys) over such a type. Field metadata and nullability are representation
//! details volas does not read.

use arrow_array::ffi::FFI_ArrowSchema;
use arrow_schema::DataType;
use volas_core::{Column, DType, Result, VolasError};

use crate::ffi::{check_schema, format_spec, live_schema, RawSchema, SchemaKind, SchemaNode};

pub use crate::import::owned_column_budget;

/// The imported dtype and the leaf properties needed for comparison probes.
#[derive(Clone, Copy)]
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

/// Admit a schema requested for one column of `dtype` (`__arrow_c_array__`): `Ok`
/// means the native export serves it; an incompatible request is an error.
///
/// # Safety
/// `schema` is null or points to a live `ArrowSchema` struct (the consumer's, which
/// this only reads).
pub unsafe fn check_column_request(schema: *const FFI_ArrowSchema, dtype: DType) -> Result<()> {
    column_request(live_schema(schema)?, dtype, "the series")
}

/// Admit a schema requested for a frame's columns (`__arrow_c_stream__`): `Ok` means
/// the native export serves it; an incompatible request is an error.
///
/// # Safety
/// `schema` is null or points to a live `ArrowSchema` struct (the consumer's, which
/// this only reads).
pub unsafe fn check_frame_request(
    schema: *const FFI_ArrowSchema,
    names: &[String],
    cols: &[Column],
) -> Result<()> {
    crate::stream::named_columns(names, cols)?;
    let node = SchemaNode::read(live_schema(schema)?)?;
    if node.format != "+s" || node.dictionary.is_some() {
        return incompatible(format!("a frame exports a struct of its columns, not the format {:?}", node.format));
    }
    if node.n_children() != cols.len() {
        return incompatible(format!(
            "field count {} differs from the frame's {} columns",
            node.n_children(),
            cols.len()
        ));
    }
    for (i, (name, col)) in names.iter().zip(cols).enumerate() {
        let field = node.child(i)?;
        let requested = SchemaNode::read(field)?.name.unwrap_or("");
        if requested != name {
            return incompatible(format!("field name {requested:?} at position {i} differs from the column {name:?}"));
        }
        column_request(field, col.dtype(), &format!("column {name:?}"))?;
    }
    Ok(())
}

fn incompatible(what: String) -> Result<()> {
    Err(VolasError::DType(format!(
        "incompatible Arrow requested_schema: {what}"
    )))
}

/// The requested type of one column admits `dtype`'s values. Only a flat type (or a
/// dictionary of one) is parsed: a nested format is refused before arrow-rs reads its
/// children, so no producer-declared child or metadata is ever walked.
///
/// # Safety
/// `s` is a live `ArrowSchema` struct.
unsafe fn column_request(s: &RawSchema, dtype: DType, what: &str) -> Result<()> {
    let node = SchemaNode::read(s)?;
    let flat = |n: &SchemaNode<'_>| !n.format.starts_with('+') && n.n_children() == 0;
    let mut is_flat = flat(&node);
    if let Some(values) = node.dictionary {
        let values = SchemaNode::read(values)?;
        is_flat &= flat(&values) && values.dictionary.is_none();
    }
    if !is_flat {
        return incompatible(format!("{what} ({dtype}) cannot cast to the nested format {:?}", node.format));
    }
    // SAFETY: a live schema whose format (and its dictionary's) is present UTF-8 and
    // flat, so arrow-rs reads no child.
    let requested = match DataType::try_from(&*(s as *const RawSchema).cast::<FFI_ArrowSchema>()) {
        Ok(requested) => requested,
        Err(e) => return incompatible(format!("{what} ({dtype}) cannot cast to the format {:?}: {e}", node.format)),
    };
    if represents(dtype, &requested) {
        return Ok(());
    }
    incompatible(format!("{what} ({dtype}) cannot cast to {requested}"))
}

/// `requested` is a representation of a `dtype` column's values.
fn represents(dtype: DType, requested: &DataType) -> bool {
    match requested {
        DataType::Dictionary(key, values) => key.is_dictionary_key_type() && represents(dtype, values),
        _ => match dtype {
            DType::F64 | DType::F32 | DType::I64 | DType::I32 => requested.is_numeric(),
            DType::Bool => *requested == DataType::Boolean,
            DType::Utf8 => matches!(requested, DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View),
            DType::Datetime => matches!(requested, DataType::Timestamp(..)),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::{Field, Fields};

    fn column(dtype: &DataType, request: DType) -> String {
        let schema = FFI_ArrowSchema::try_from(dtype).unwrap();
        // SAFETY: a live schema this test owns.
        match unsafe { check_column_request(&schema, request) } {
            Ok(()) => "ok".into(),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn a_column_request_is_admitted_by_its_value_family() {
        let dict = |v: DataType| DataType::Dictionary(Box::new(DataType::Int8), Box::new(v));
        assert_eq!(column(&DataType::Int8, DType::F64), "ok");
        assert_eq!(column(&DataType::Decimal128(9, 2), DType::I32), "ok");
        assert_eq!(column(&DataType::Boolean, DType::Bool), "ok");
        assert_eq!(column(&DataType::Utf8View, DType::Utf8), "ok");
        assert_eq!(column(&dict(DataType::Utf8), DType::Utf8), "ok");
        assert_eq!(column(&DataType::Timestamp(arrow_schema::TimeUnit::Second, None), DType::Datetime), "ok");
        let refused = column(&DataType::Utf8, DType::F64);
        assert!(refused.contains("incompatible Arrow requested_schema: the series (float64) cannot cast to Utf8"), "{refused}");
        assert!(column(&DataType::Int64, DType::Datetime).contains("cannot cast to Int64"));
        assert!(column(&dict(DataType::Float64), DType::Bool).contains("cannot cast to Dictionary"));
        let list = DataType::List(Field::new("item", DataType::Float64, true).into());
        assert!(column(&list, DType::F64).contains(r#"nested format "+l""#));
        assert!(column(&dict(list), DType::F64).contains("nested format"));
    }

    #[test]
    fn a_frame_request_names_every_column_in_order() {
        let cols = [Column::f64(vec![1.0])];
        let names = ["a".to_string()];
        let check = |dtype: &DataType| {
            let schema = FFI_ArrowSchema::try_from(dtype).unwrap();
            // SAFETY: a live schema this test owns.
            match unsafe { check_frame_request(&schema, &names, &cols) } {
                Ok(()) => "ok".to_string(),
                Err(e) => e.to_string(),
            }
        };
        let request = |fields: &[(&str, DataType)]| {
            DataType::Struct(Fields::from_iter(fields.iter().map(|(n, t)| Field::new(*n, t.clone(), true))))
        };
        assert_eq!(check(&request(&[("a", DataType::Float32)])), "ok");
        assert!(check(&request(&[])).contains("field count 0 differs from the frame's 1 columns"));
        assert!(check(&request(&[("b", DataType::Float64)])).contains(r#"field name "b" at position 0"#));
        assert!(check(&request(&[("a", DataType::Boolean)])).contains(r#"column "a" (float64) cannot cast to Boolean"#));
        assert!(check(&DataType::Float64).contains(r#"not the format "g""#));
        // every column has its one name: a request naming fewer is not checked short
        let request_a = FFI_ArrowSchema::try_from(&request(&[("a", DataType::Float64)])).unwrap();
        let two = [Column::f64(vec![1.0]), Column::f64(vec![2.0])];
        for (names, cols) in [(&["a".to_string(), "b".to_string()][..], &cols[..]), (&names[..0], &cols[..]), (&names[..], &two[..1])] {
            // SAFETY: a live schema this test owns.
            let error = unsafe { check_frame_request(&request_a, names, cols) }.map_err(|e| e.to_string());
            assert_eq!(error, if names.len() == cols.len() { Ok(()) } else { Err(format!("value error: {} names for {} columns", names.len(), cols.len())) });
        }
        // SAFETY: a null request is refused before any read.
        let released = unsafe { check_frame_request(std::ptr::null(), &names, &cols) }.unwrap_err();
        assert!(released.to_string().contains("released"));
    }

    #[test]
    fn schema_dtype_rejects_misaligned_and_null_pointers() {
        let schema = FFI_ArrowSchema::try_from(&DataType::Float64).unwrap();
        let mut block = vec![0u64; std::mem::size_of::<FFI_ArrowSchema>() / 8 + 2];
        let misaligned = (block.as_mut_ptr() as *mut u8)
            .wrapping_add(1)
            .cast::<FFI_ArrowSchema>();
        assert!(!misaligned.is_aligned());
        // SAFETY: `schema` is a live `FFI_ArrowSchema`; `misaligned` has `size_of::<FFI_ArrowSchema>()`
        // writable bytes inside `block`. `schema` retains ownership and runs its release on drop.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&schema as *const FFI_ArrowSchema).cast::<u8>(),
                misaligned.cast::<u8>(),
                std::mem::size_of::<FFI_ArrowSchema>(),
            );
        }
        // SAFETY: `misaligned` points to a bitwise copy of a live schema at a 1-byte offset;
        // `schema_dtype` must reject it before dereferencing.
        let err = unsafe { crate::ffi::schema_dtype(misaligned) }.unwrap_err();
        assert!(err.to_string().contains("not aligned"), "{err}");

        // SAFETY: a null schema pointer is rejected before any read.
        let err = unsafe { crate::ffi::schema_dtype(std::ptr::null()) }.unwrap_err();
        assert!(err.to_string().contains("released"), "{err}");

        // SAFETY: `&schema` is an aligned live schema owned by this test.
        assert_eq!(unsafe { crate::ffi::schema_dtype(&schema) }.unwrap(), DType::F64);
    }
}
