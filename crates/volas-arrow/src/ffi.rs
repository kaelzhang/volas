//! The Arrow **C-Data interface** for a `Column`: produce / consume the `FFI_Arrow*`
//! structs the PyCapsule protocol (`__arrow_c_array__`) moves across the boundary.
//! All arrow-rs use stays here — the Python layer only wraps these structs in capsules.

use std::ffi::{c_char, c_void, CStr};

use arrow_array::ffi::{from_ffi, to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::{Array, OffsetSizeTrait};
use arrow_data::ArrayData;
use arrow_schema::{ArrowError, DataType};
use volas_core::Column;

use crate::{column_to_arrow, import::column_from_validated_data};

/// A column as the two owned Arrow C-Data structs (array + schema). The data buffer is
/// shared (no copy) — the structs carry a release callback that drops the keep-alive.
pub fn column_to_c_data(col: &Column) -> Result<(FFI_ArrowArray, FFI_ArrowSchema), ArrowError> {
    to_ffi(&crate::export::column_to_data(col))
}

/// Just the C-Data schema for a column (the `__arrow_c_schema__` half).
pub fn column_to_c_schema(col: &Column) -> Result<FFI_ArrowSchema, ArrowError> {
    FFI_ArrowSchema::try_from(column_to_arrow(col).data_type())
}

/// A column from an Arrow C-Data pair: consumes `array`, reads `schema`. The data
/// buffer is borrowed where layouts match, under the crate's immutability contract.
///
/// # Safety
/// `array` / `schema` must be a valid, not-yet-released Arrow C-Data pair (the
/// contract the exporting producer guarantees). The producer and every alias must
/// never write borrowed memory while imported columns or views survive.
pub unsafe fn column_from_c_data(
    array: FFI_ArrowArray,
    schema: &FFI_ArrowSchema,
) -> Result<Column, ArrowError> {
    column_from_c_data_with_copy(array, schema, crate::DEFAULT_IMPORT_COPY)
}

/// Import a C-Data pair with an explicit ownership policy.
///
/// # Safety
/// The pair must be valid and live. For `copy=false`, the producer and every alias
/// must never write borrowed memory again while imported columns or views survive.
pub unsafe fn column_from_c_data_with_copy(
    array: FFI_ArrowArray,
    schema: &FFI_ArrowSchema,
    copy: bool,
) -> Result<Column, ArrowError> {
    check_schema(schema, SchemaKind::Column)?;
    import_c_array(array, schema, copy)
}

/// Import a live C-Data pair whose schema has passed `check_schema`.
unsafe fn import_c_array(
    array: FFI_ArrowArray,
    schema: &FFI_ArrowSchema,
    copy: bool,
) -> Result<Column, ArrowError> {
    check_array(&array)?;
    let data = from_ffi(array, schema)?;
    validate_imported(&data)?;
    column_from_validated_data(data, copy)
}

/// The widest item admitted by `check_schema` (`Decimal256`). Arrow-rs
/// multiplies the length by the bit width before rounding to bytes.
const WIDEST_ITEM_BITS: usize = 256;

/// The C ABI `ArrowArray` struct (the Arrow C Data Interface spec's stable layout), as
/// `FFI_ArrowArray` wraps it field for field: what must be checked before arrow-rs
/// reads a foreign array.
#[repr(C)]
struct RawArray {
    length: i64,
    null_count: i64,
    offset: i64,
    n_buffers: i64,
    n_children: i64,
    buffers: *mut *const c_void,
    children: *mut *mut RawArray,
    dictionary: *mut RawArray,
    release: Option<unsafe extern "C" fn(*mut RawArray)>,
    private_data: *mut c_void,
}

/// A foreign array's own fields — and its children's and dictionary's — are what
/// arrow-rs's import may compute with, where it would otherwise panic or wrap: a
/// non-negative `length` and `offset` naming buffer lengths the address space holds
/// (it computes `(offset + length + 1) × item size` unchecked), a null count of at
/// most `length` (or `-1`, unknown) with a validity bitmap when it is not 0 (arrow-rs
/// drops the count), and buffer / child pointers that are there when they are counted.
pub(crate) fn check_array(array: &FFI_ArrowArray) -> Result<(), ArrowError> {
    // SAFETY: `FFI_ArrowArray` is `#[repr(C)]` over exactly this struct.
    check_raw_array(unsafe { &*(array as *const FFI_ArrowArray).cast::<RawArray>() })
}

fn check_raw_array(a: &RawArray) -> Result<(), ArrowError> {
    let malformed = |what: String| Err(ArrowError::InvalidArgumentError(format!("malformed Arrow array: {what}")));
    let items = (a.length >= 0 && a.offset >= 0)
        .then(|| (a.offset as usize).checked_add(a.length as usize)?.checked_add(1))
        .flatten();
    let bytes = match a.n_buffers {
        0 | 1 => items.map(|n| n.div_ceil(8)), // a validity bitmap at most
        _ => items.and_then(|n| n.checked_mul(WIDEST_ITEM_BITS)).map(|bits| bits / 8),
    };
    if bytes.is_none_or(|bytes| bytes > isize::MAX as usize) {
        return malformed(format!("the offset ({}) and length ({}) are out of range", a.offset, a.length));
    }
    if a.n_buffers < 0 || (a.n_buffers > 0 && a.buffers.is_null()) {
        return malformed("the buffers are inconsistent".into());
    }
    // SAFETY: a non-null `buffers` holds `n_buffers` pointers (the producer's contract).
    let bitmap = a.n_buffers > 0 && !unsafe { *a.buffers }.is_null();
    if a.null_count < -1 || a.null_count > a.length || (a.null_count > 0 && a.n_buffers > 0 && !bitmap) {
        return malformed(format!("a null count of {} for {} cells", a.null_count, a.length));
    }
    if a.n_children < 0 || (a.n_children > 0 && a.children.is_null()) {
        return malformed("the children are inconsistent".into());
    }
    for i in 0..a.n_children as usize {
        // SAFETY: a non-null `children` holds `n_children` pointers.
        let child = unsafe { *a.children.add(i) };
        if child.is_null() {
            return malformed("a child array is null".into());
        }
        // SAFETY: a non-null child pointer points at the child's struct.
        check_raw_array(unsafe { &*child })?;
    }
    // SAFETY: a non-null dictionary pointer points at the dictionary's struct.
    unsafe { a.dictionary.as_ref() }.map_or(Ok(()), check_raw_array)
}

/// Check foreign C-Data before any of it is read: arrow-rs imports it unchecked, but a
/// producer's buffers are untrusted. Layout, buffer sizes and the null count are
/// checked for every array (children included), and values in full — except a string
/// array's UTF-8, which the volas string buffer checks itself on import: Arrow leaves a
/// null slot's bytes unspecified, while arrow-rs's full check would reject them. Its
/// offsets are still checked here (in range, monotonic), so nothing — concatenation
/// included — slices by a malformed offset.
pub(crate) fn validate_imported(data: &ArrayData) -> Result<(), ArrowError> {
    match data.data_type() {
        DataType::Utf8 if data.is_empty() => return empty_string_array::<i32>(data),
        DataType::LargeUtf8 if data.is_empty() => return empty_string_array::<i64>(data),
        _ => {}
    }
    data.validate()?;
    data.validate_nulls()?;
    match data.data_type() {
        DataType::Utf8 => string_offsets_in_range::<i32>(data)?,
        DataType::LargeUtf8 => string_offsets_in_range::<i64>(data)?,
        _ => data.validate_values()?,
    }
    data.child_data().iter().try_for_each(validate_imported)
}

/// An empty string array, checked as far as building it reads it. Arrow's full check
/// does not apply: a zero-length slice keeps its parent's offset, which arrow-rs's
/// C-Data import pairs with an empty value buffer. What the array is built from must
/// still hold: its two buffers (offsets, values) and an aligned offsets buffer.
fn empty_string_array<O: OffsetSizeTrait>(data: &ArrayData) -> Result<(), ArrowError> {
    let invalid = |what: String| Err(ArrowError::InvalidArgumentError(what));
    if data.buffers().len() != 2 {
        return invalid(format!("a string array has 2 buffers (offsets and values), got {}", data.buffers().len()));
    }
    // the offsets buffer spans `offset + 1` offsets ([`check_array`] keeps that in
    // range, and a null count within the length, 0 here); it is read as `O`s, so it
    // must be aligned for them
    if !(data.buffers()[0].as_ptr() as usize).is_multiple_of(std::mem::align_of::<O>()) {
        return invalid(format!("a string array's offsets buffer is not aligned to {} bytes", std::mem::size_of::<O>()));
    }
    Ok(())
}

/// A string array's offsets (its `len + 1` window) are monotonic and inside the value
/// buffer. Assumes `validate()` passed (the offset buffer holds the window).
fn string_offsets_in_range<O: OffsetSizeTrait>(data: &ArrayData) -> Result<(), ArrowError> {
    let window = &data.buffers()[0].typed_data::<O>()[data.offset()..=data.offset() + data.len()];
    let limit = data.buffers()[1].len();
    let mut prev = 0usize;
    for (i, o) in window.iter().enumerate() {
        match o.to_usize() {
            Some(o) if o <= limit && (i == 0 || prev <= o) => prev = o,
            _ => {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "invalid string buffer: offset {i} ({o:?}) is out of range or not monotonic"
                )))
            }
        }
    }
    Ok(())
}

/// A column from the two PyCapsule payload pointers of the `__arrow_c_array__`
/// protocol. Moves the array out of its capsule — leaving an empty (already-released)
/// struct so the capsule's own destructor becomes a no-op — and borrows the schema,
/// which its capsule still owns. Keeps the whole FFI dance inside this crate so the
/// Python layer hands over only raw `c_void` pointers.
///
/// # Safety
/// `array` / `schema` must be the live capsule payloads of a valid C-Data pair
/// (named `"arrow_array"` / `"arrow_schema"`), not yet consumed. The producer and every
/// alias must never write borrowed memory while imported columns or views survive.
pub unsafe fn column_from_c_capsules(
    array: *mut c_void,
    schema: *const c_void,
) -> Result<Column, ArrowError> {
    column_from_c_capsules_with_copy(array, schema, crate::DEFAULT_IMPORT_COPY)
}

/// Consume live capsule payloads with an explicit ownership policy.
///
/// # Safety
/// Payloads must satisfy `column_from_c_capsules`'s safety condition. For
/// `copy=false`, all producer aliases must remain immutable for the borrow lifetime.
pub unsafe fn column_from_c_capsules_with_copy(
    array: *mut c_void,
    schema: *const c_void,
    copy: bool,
) -> Result<Column, ArrowError> {
    // A capsule pair may already have been consumed (by volas or another library):
    // a released struct's pointers dangle, so check `release` before reading either.
    if array.is_null() || (*(array as *const FFI_ArrowArray)).is_released() {
        return Err(released("array"));
    }
    let schema = schema.cast::<FFI_ArrowSchema>();
    check_schema(schema, SchemaKind::Column)?;
    let array = std::ptr::replace(array as *mut FFI_ArrowArray, FFI_ArrowArray::empty());
    import_c_array(array, &*schema, copy)
}

fn released(what: &str) -> ArrowError {
    ArrowError::CDataInterface(format!(
        "the Arrow {what} was already released (a capsule can be consumed only once)"
    ))
}

/// The head of the C ABI `ArrowSchema` struct (the Arrow C Data Interface spec's
/// stable layout): what must be checked before arrow-rs reads a foreign schema.
#[repr(C)]
struct RawSchema {
    format: *const c_char,
    name: *const c_char,
    metadata: *const c_char,
    flags: i64,
    n_children: i64,
    children: *mut *mut RawSchema,
    dictionary: *mut RawSchema,
    release: Option<unsafe extern "C" fn(*mut RawSchema)>,
    private_data: *mut c_void,
}

#[derive(Clone, Copy)]
pub(crate) enum SchemaKind {
    Column,
    Stream,
}

/// Check a live schema and admit only formats volas can import before Arrow
/// interprets the value buffers. A stream has one struct envelope, with column
/// schemas for its fields. A dictionary's values obey the same column rules.
///
/// # Safety
/// `schema` is null or points to an `ArrowSchema` struct.
pub(crate) unsafe fn check_schema(
    schema: *const FFI_ArrowSchema,
    kind: SchemaKind,
) -> Result<(), ArrowError> {
    let s = schema.cast::<RawSchema>();
    if s.is_null() || (*s).release.is_none() {
        return Err(released("schema"));
    }
    check_schema_fields(s, kind)
}

unsafe fn check_schema_fields(s: *const RawSchema, kind: SchemaKind) -> Result<(), ArrowError> {
    let malformed = |what: &str| ArrowError::CDataInterface(format!("malformed Arrow schema: {what}"));
    let s = &*s;
    let format = (!s.format.is_null())
        .then(|| CStr::from_ptr(s.format).to_str().ok())
        .flatten()
        .ok_or_else(|| malformed("the format is missing or not UTF-8"))?;
    let dictionary = !s.dictionary.is_null();
    match kind {
        SchemaKind::Column if !is_column_format(format, dictionary) => {
            return Err(ArrowError::NotYetImplemented(format!("unsupported Arrow column format {format:?}")));
        }
        SchemaKind::Stream if format != "+s" || dictionary => {
            return Err(ArrowError::CDataInterface(format!(
                "unsupported Arrow stream format {format:?}: expected a struct of columns"
            )));
        }
        _ => {}
    }
    if !s.name.is_null() && CStr::from_ptr(s.name).to_str().is_err() {
        return Err(malformed("a field name is not UTF-8"));
    }
    if s.n_children < 0 || (s.n_children > 0 && s.children.is_null()) {
        return Err(malformed("the children are inconsistent"));
    }
    for i in 0..s.n_children as usize {
        let child = *s.children.add(i);
        if child.is_null() {
            return Err(malformed("a child schema is null"));
        }
        check_schema_fields(child, SchemaKind::Column)?;
    }
    if dictionary {
        check_schema_fields(s.dictionary, SchemaKind::Column)?;
    }
    Ok(())
}

fn is_column_format(format: &str, dictionary: bool) -> bool {
    match format.as_bytes() {
        b"c" | b"C" | b"s" | b"S" | b"i" | b"I" | b"l" | b"L" => true,
        // Only integer formats can be dictionary keys.
        _ if dictionary => false,
        b"n" | b"b" | b"f" | b"g" | b"u" | b"U" | b"vu" | b"tdD" | b"tdm" => true,
        [b't', b's', b's' | b'm' | b'u' | b'n', b':', ..] => true,
        [b'd', b':', ..] => {
            let mut parts = format[2..].splitn(3, ',').skip(1);
            // Decimal128 may omit its width. Arrow parses precision and scale.
            parts.next().is_some() && matches!(parts.next(), None | Some("128" | "256"))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::null_mut;

    unsafe extern "C" fn noop(_: *mut RawSchema) {}

    fn raw(format: *const c_char, name: *const c_char) -> RawSchema {
        RawSchema {
            format,
            name,
            metadata: std::ptr::null(),
            flags: 0,
            n_children: 0,
            children: null_mut(),
            dictionary: null_mut(),
            release: Some(noop),
            private_data: null_mut(),
        }
    }

    fn check(s: &RawSchema) -> String {
        // SAFETY: `s` is a live, fully initialised RawSchema.
        match unsafe { check_schema((s as *const RawSchema).cast(), SchemaKind::Column) } {
            Ok(()) => "ok".into(),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn foreign_schemas_are_checked_before_arrow_reads_them() {
        let (fmt, bad) = (c"l".as_ptr(), c"\xff".as_ptr());
        assert_eq!(check(&raw(fmt, c"x".as_ptr())), "ok");
        // SAFETY: `noop` ignores its argument (it only stands in for a live release).
        unsafe { noop(null_mut()) };
        // SAFETY: a null pointer is rejected before any read.
        assert!(unsafe { check_schema(std::ptr::null(), SchemaKind::Column) }.unwrap_err().to_string().contains("released"));
        let mut released = raw(fmt, std::ptr::null());
        released.release = None;
        assert!(check(&released).contains("released"));
        assert!(check(&raw(std::ptr::null(), std::ptr::null())).contains("format"));
        assert!(check(&raw(bad, std::ptr::null())).contains("format"));
        assert!(check(&raw(fmt, bad)).contains("name"));
        let mut negative = raw(fmt, std::ptr::null());
        negative.n_children = -1;
        assert!(check(&negative).contains("children"));
        let mut missing = raw(fmt, std::ptr::null());
        missing.n_children = 1;
        assert!(check(&missing).contains("children"));
        let mut slots: [*mut RawSchema; 1] = [null_mut()];
        let mut null_child = raw(fmt, std::ptr::null());
        null_child.n_children = 1;
        null_child.children = slots.as_mut_ptr();
        assert!(check(&null_child).contains("child schema is null"));
        let mut child = raw(bad, std::ptr::null());
        // SAFETY: `children` points at the live one-slot array above.
        unsafe { *null_child.children = &mut child };
        assert!(check(&null_child).contains("format"));
        let mut dict_value = raw(bad, std::ptr::null());
        let mut with_dict = raw(fmt, std::ptr::null());
        with_dict.dictionary = &mut dict_value;
        assert!(check(&with_dict).contains("format"));
        with_dict.format = c"g".as_ptr();
        assert!(check(&with_dict).contains(r#"unsupported Arrow column format "g""#));

        let column = FFI_ArrowSchema::try_from(&DataType::Int64).unwrap();
        // SAFETY: a live column schema handed to the stream admission check.
        let wrong_root = unsafe { check_schema(&column, SchemaKind::Stream) }.unwrap_err();
        assert!(wrong_root.to_string().contains(r#"unsupported Arrow stream format "l""#));
    }

    unsafe extern "C" fn released(array: *mut RawArray) {
        // SAFETY: the consumer passes the live struct it is releasing.
        unsafe { (*array).release = None };
    }

    #[test]
    fn unsupported_columns_are_rejected_by_c_format() {
        let types = [
            (DataType::FixedSizeBinary(64), "w:64"),
            (DataType::FixedSizeList(
                std::sync::Arc::new(arrow_schema::Field::new("item", DataType::Int64, true)), 64,
            ), "+w:64"),
            (DataType::Dictionary(
                Box::new(DataType::Int32), Box::new(DataType::FixedSizeBinary(64)),
            ), "w:64"),
        ];
        for (dtype, format) in types {
            let (array, schema) = to_ffi(&ArrayData::new_empty(&dtype)).unwrap();
            // SAFETY: arrow-rs just exported the live pair.
            let result = unsafe { column_from_c_data_with_copy(array, &schema, false) };
            let error = result.unwrap_err().to_string();
            assert!(error.contains(&format!("unsupported Arrow column format {format:?}")), "{error}");
        }
    }

    /// The C-format admission and the import dispatch name one set of types: a
    /// type is admitted exactly when volas can import it.
    #[test]
    fn admitted_formats_are_exactly_the_importable_types() {
        use arrow_schema::{Field, IntervalUnit, TimeUnit};
        use std::sync::Arc;
        let item = || Arc::new(Field::new("item", DataType::Int64, true));
        let tz = Some("UTC".into());
        let types = [
            DataType::Null, DataType::Boolean, DataType::Int8, DataType::Int16, DataType::Int32,
            DataType::Int64, DataType::UInt8, DataType::UInt16, DataType::UInt32, DataType::UInt64,
            DataType::Float16, DataType::Float32, DataType::Float64,
            DataType::Timestamp(TimeUnit::Second, None), DataType::Timestamp(TimeUnit::Millisecond, None),
            DataType::Timestamp(TimeUnit::Microsecond, None), DataType::Timestamp(TimeUnit::Nanosecond, tz),
            DataType::Date32, DataType::Date64, DataType::Time32(TimeUnit::Second),
            DataType::Time64(TimeUnit::Nanosecond), DataType::Duration(TimeUnit::Second),
            DataType::Interval(IntervalUnit::MonthDayNano), DataType::Decimal128(12, 2),
            DataType::Decimal256(40, 2), DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View,
            DataType::Binary, DataType::LargeBinary, DataType::BinaryView, DataType::FixedSizeBinary(64),
            DataType::List(item()), DataType::LargeList(item()), DataType::FixedSizeList(item(), 64),
            DataType::Struct(vec![Field::new("a", DataType::Int64, true)].into()),
        ];
        for dtype in types {
            let format = FFI_ArrowSchema::try_from(&dtype).unwrap().format().to_owned();
            let imported = crate::chunks::owned_chunks(&[arrow_array::new_empty_array(&dtype)]).is_ok();
            assert_eq!(is_column_format(&format, false), imported, "{dtype:?} ({format:?})");
            let keyed = DataType::Dictionary(Box::new(DataType::Int32), Box::new(dtype.clone()));
            let dictionary = crate::chunks::owned_chunks(&[arrow_array::new_empty_array(&keyed)]).is_ok();
            assert_eq!(imported, dictionary, "dictionary of {dtype:?}");
        }
        for key in ["c", "C", "s", "S", "i", "I", "l", "L"] {
            assert!(is_column_format(key, true));
        }
        assert!(!is_column_format("g", true));
    }

    /// An empty string array still has its two buffers (offsets, values): a producer
    /// handing over none is refused before arrow-rs builds — and asserts on — the array.
    #[test]
    fn an_empty_string_array_without_its_buffers_is_refused() {
        for dtype in [DataType::Utf8, DataType::LargeUtf8] {
            let bare = RawArray {
                length: 0,
                null_count: 0,
                offset: 0,
                n_buffers: 0,
                n_children: 0,
                buffers: null_mut(),
                children: null_mut(),
                dictionary: null_mut(),
                release: Some(released),
                private_data: null_mut(),
            };
            // SAFETY: `RawArray` is the C-Data array struct `FFI_ArrowArray` wraps, field
            // for field; the array is live until its `release` runs.
            let array = unsafe { std::mem::transmute::<RawArray, FFI_ArrowArray>(bare) };
            let schema = FFI_ArrowSchema::try_from(&dtype).unwrap();
            // SAFETY: a live C-Data pair, as a faulty producer exports it.
            let err = unsafe { column_from_c_data_with_copy(array, &schema, true) }.unwrap_err();
            assert!(err.to_string().contains("2 buffers"), "{err}");
            // the empty array a real producer exports is still read
            let whole = column_to_arrow(&Column::str(Vec::new()));
            let (array, schema) = to_ffi(&whole.to_data()).unwrap();
            // SAFETY: a live, just-exported C-Data pair.
            assert_eq!(unsafe { column_from_c_data_with_copy(array, &schema, true) }.unwrap().len(), 0);
        }
    }

    /// A foreign array struct is checked field by field before arrow-rs reads it.
    #[test]
    fn foreign_array_fields_are_checked_before_arrow_reads_them() {
        let blank = || RawArray {
            length: 2,
            null_count: 0,
            offset: 0,
            n_buffers: 0,
            n_children: 0,
            buffers: null_mut(),
            children: null_mut(),
            dictionary: null_mut(),
            release: Some(released),
            private_data: null_mut(),
        };
        let check = |a: &RawArray| match check_raw_array(a) {
            Ok(()) => "ok".to_string(),
            Err(e) => e.to_string(),
        };
        assert_eq!(check(&blank()), "ok");
        for (length, offset) in [(-1, 0), (0, -1)] {
            assert!(check(&RawArray { length, offset, ..blank() }).contains("out of range"));
        }
        // a bitmap-only array may be as long as the C type allows; values scale by item
        assert_eq!(check(&RawArray { length: i64::MAX - 1, ..blank() }), "ok");
        let mut slots: [*const c_void; 2] = [std::ptr::null(), std::ptr::null()];
        let with_buffers = |n: i64, buffers: *mut *const c_void| RawArray { n_buffers: n, buffers, ..blank() };
        assert!(check(&RawArray { length: i64::MAX / 16, ..with_buffers(2, slots.as_mut_ptr()) }).contains("out of range"));
        assert!(check(&with_buffers(-1, null_mut())).contains("buffers are inconsistent"));
        assert!(check(&with_buffers(2, null_mut())).contains("buffers are inconsistent"));
        for null_count in [-2, 3] {
            assert!(check(&RawArray { null_count, ..blank() }).contains("null count"));
        }
        assert_eq!(check(&RawArray { null_count: -1, ..with_buffers(2, slots.as_mut_ptr()) }), "ok");
        // nulls counted without a validity bitmap
        assert!(check(&RawArray { null_count: 1, ..with_buffers(2, slots.as_mut_ptr()) }).contains("a null count of 1 for 2 cells"));
        let bits = [0b01u8];
        slots[0] = bits.as_ptr().cast();
        assert_eq!(check(&RawArray { null_count: 1, ..with_buffers(2, slots.as_mut_ptr()) }), "ok");
        assert!(check(&RawArray { n_children: -1, ..blank() }).contains("children are inconsistent"));
        assert!(check(&RawArray { n_children: 1, ..blank() }).contains("children are inconsistent"));
        let mut children: [*mut RawArray; 1] = [null_mut()];
        assert!(check(&RawArray { n_children: 1, children: children.as_mut_ptr(), ..blank() }).contains("child array is null"));
        let mut child = RawArray { length: -1, ..blank() };
        children[0] = &mut child;
        assert!(check(&RawArray { n_children: 1, children: children.as_mut_ptr(), ..blank() }).contains("out of range"));
        // SAFETY: `children[0]` points at `child`, live on this frame.
        unsafe { (*children[0]).length = 2 };
        assert_eq!(check(&RawArray { n_children: 1, children: children.as_mut_ptr(), ..blank() }), "ok");
        let mut dictionary = RawArray { offset: -3, ..blank() };
        assert!(check(&RawArray { dictionary: &mut dictionary, ..blank() }).contains("out of range"));
    }

    #[test]
    fn primitive_buffer_bound_accounts_for_arrow_rusts_bit_arithmetic() {
        let mut slots = [std::ptr::null::<c_void>(); 2];
        let array = RawArray {
            length: (usize::MAX / 256) as i64,
            null_count: 0,
            offset: 0,
            n_buffers: 2,
            n_children: 0,
            buffers: slots.as_mut_ptr(),
            children: null_mut(),
            dictionary: null_mut(),
            release: Some(released),
            private_data: null_mut(),
        };
        let error = check_raw_array(&array).unwrap_err().to_string();
        assert!(error.contains("out of range"), "{error}");
    }

    /// An empty string array whose offsets buffer starts at `offsets`, imported as a
    /// producer exports it with `offset` and `null_count`.
    fn import_empty_strings(dtype: &DataType, offsets: *const c_void, offset: i64, null_count: i64) -> Result<Column, ArrowError> {
        let values = [0u8; 8];
        let mut buffers: [*const c_void; 3] = [std::ptr::null(), offsets, values.as_ptr().cast()];
        let raw = RawArray {
            length: 0,
            null_count,
            offset,
            n_buffers: 3,
            n_children: 0,
            buffers: buffers.as_mut_ptr(),
            children: null_mut(),
            dictionary: null_mut(),
            release: Some(released),
            private_data: null_mut(),
        };
        // SAFETY: `RawArray` is the C-Data array struct `FFI_ArrowArray` wraps, field for
        // field; it and the buffers it points to live until the import returns.
        let array = unsafe { std::mem::transmute::<RawArray, FFI_ArrowArray>(raw) };
        let schema = FFI_ArrowSchema::try_from(dtype).unwrap();
        // SAFETY: a live C-Data pair, as a faulty producer exports it.
        unsafe { column_from_c_data_with_copy(array, &schema, true) }
    }

    /// An empty string array is still checked as far as building it reads it: a
    /// misaligned offsets buffer, an offset past it (or negative) and a null count are
    /// refused with an error — never a panic inside arrow-rs.
    #[test]
    fn an_empty_string_array_is_checked_before_it_is_built() {
        let offsets = [0u64; 4]; // 32 zeroed bytes, aligned for either offset width
        let base = offsets.as_ptr().cast::<u8>();
        for dtype in [DataType::Utf8, DataType::LargeUtf8] {
            let refused = |offsets: *const u8, offset: i64, null_count: i64| {
                std::panic::catch_unwind(|| import_empty_strings(&dtype, offsets.cast(), offset, null_count))
                    .expect("an error, not a panic")
                    .expect_err("refused")
                    .to_string()
            };
            // SAFETY: one byte into the 32-byte buffer above.
            let misaligned = unsafe { base.add(1) };
            assert!(refused(misaligned, 0, 0).contains("not aligned"));
            assert!(refused(base, 1 << 62, 0).contains("out of range"));
            assert!(refused(base, -1, 0).contains("out of range"));
            assert!(refused(base, 0, 5).contains("a null count of 5 for 0 cells"));
            // a zero-length slice at an offset inside its parent's offsets is read
            assert_eq!(import_empty_strings(&dtype, base.cast(), 2, 0).unwrap().len(), 0);
        }
    }
}
