//! The Arrow **C-Data interface** for a `Column`: produce / consume the `FFI_Arrow*`
//! structs the PyCapsule protocol (`__arrow_c_array__`) moves across the boundary.
//! All arrow-rs use stays here — the Python layer only wraps these structs in capsules.

use std::ffi::{c_char, c_void, CStr};

use arrow_array::ffi::{from_ffi, to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::OffsetSizeTrait;
use arrow_buffer::bit_chunk_iterator::UnalignedBitChunk;
use arrow_data::ArrayData;
use arrow_schema::{ArrowError, DataType, Field, Fields};
use volas_core::Column;

use crate::ImportOptions;
use crate::import::column_from_validated_data;

/// A column as the two owned Arrow C-Data structs (array + schema). The data buffer is
/// shared (no copy) — the structs carry a release callback that drops the keep-alive.
pub fn column_to_c_data(col: &Column) -> Result<(FFI_ArrowArray, FFI_ArrowSchema), ArrowError> {
    to_ffi(&crate::export::column_to_data(col)?)
}

/// Just the C-Data schema for a column (the `__arrow_c_schema__` half).
pub fn column_to_c_schema(col: &Column) -> Result<FFI_ArrowSchema, ArrowError> {
    FFI_ArrowSchema::try_from(&crate::export::arrow_type(col.dtype()))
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
    column_from_c_data_with(array, schema, ImportOptions::default())
}

/// Import a C-Data pair with explicit options (ownership and memory budget).
///
/// # Safety
/// The pair must be valid and live. For `copy=false`, the producer and every alias
/// must never write borrowed memory again while imported columns or views survive.
pub unsafe fn column_from_c_data_with(
    array: FFI_ArrowArray,
    schema: &FFI_ArrowSchema,
    options: ImportOptions,
) -> Result<Column, ArrowError> {
    check_schema(schema, SchemaKind::Column)?;
    import_c_array(array, schema, options)
}

/// Import a live C-Data pair whose schema has passed `check_schema`.
unsafe fn import_c_array(
    array: FFI_ArrowArray,
    schema: &FFI_ArrowSchema,
    options: ImportOptions,
) -> Result<Column, ArrowError> {
    check_array(&array, schema)?;
    column_from_validated_data(validate_imported(from_ffi(array, schema)?)?, options)
}

/// The bits of one item of an admitted `format`'s widest buffer — the one whose extent
/// arrow-rs computes from the window, multiplying the length by this width before
/// rounding to bytes: a bit of a validity bitmap (`n`, `+s`) or a bool, a primitive's
/// width, a string's offset, a view. A dictionary's format is its keys'.
fn item_bits(format: &[u8]) -> usize {
    match format {
        b"n" | b"+s" | b"b" => 1,
        b"c" | b"C" => 8,
        b"s" | b"S" => 16,
        b"i" | b"I" | b"f" | b"u" | b"tdD" => 32,
        b"l" | b"L" | b"g" | b"U" | b"tdm" | [b't', b's', ..] => 64,
        b"vu" => 128,
        [b'd', b':', ..] if !format.ends_with(b",256") => 128,
        _ => 256, // `Decimal256`, the widest
    }
}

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

/// A foreign array — its children and dictionary with it, each paired with its
/// schema — admitted before arrow-rs's import reads any of it. That import computes
/// with the struct's fields unchecked and reads two kinds of buffer contents before
/// anything is validated: a string array's last offset (an aligned load) and a string
/// view array's variadic buffer sizes (an aligned slice). So the fields must be in
/// range: a non-negative `length` and `offset` whose buffer extents fit in an `isize`
/// (arrow-rs computes `(offset + length + 1) × item size` unchecked), a null count of
/// at most `length` (or `-1`, unknown) with a validity bitmap when it is not 0 (arrow-rs
/// drops the count) and, when it is 0, a bitmap holding no null in the array's window
/// (arrow-rs drops such a bitmap), as many buffers as the format has, and buffer / child pointers
/// that are there when they are counted. And the contents it reads must be sound:
/// aligned, present, and naming sizes an `isize` holds (see [`check_buffers`]).
///
/// What no consumer of the C-Data interface can check is that the producer's memory
/// backs the extents those fields declare: a buffer shorter than its declared length
/// is the producer's fault, and reading it is undefined behaviour.
///
/// `schema` must have passed [`check_schema`].
pub(crate) fn check_array(array: &FFI_ArrowArray, schema: &FFI_ArrowSchema) -> Result<(), ArrowError> {
    // SAFETY: `FFI_ArrowArray` / `FFI_ArrowSchema` are `#[repr(C)]` over exactly these
    // structs (the C-Data ABI).
    unsafe {
        check_raw_array(
            &*(array as *const FFI_ArrowArray).cast::<RawArray>(),
            &*(schema as *const FFI_ArrowSchema).cast::<RawSchema>(),
        )
    }
}

fn malformed<T>(what: String) -> Result<T, ArrowError> {
    Err(ArrowError::InvalidArgumentError(format!("malformed Arrow array: {what}")))
}

/// Buffer `i` of a counted (`i < n_buffers`), non-null buffer list; read unaligned,
/// as arrow-rs reads it.
fn buffer(a: &RawArray, i: usize) -> *const u8 {
    // SAFETY: a non-null `buffers` holds `n_buffers` pointers (the producer's contract).
    unsafe { a.buffers.add(i).read_unaligned() }.cast()
}

/// A count or position the C ABI carries as an `i64`, as a `usize`: `None` when this
/// target cannot represent it — a negative value, or one past `usize::MAX` on a 32-bit
/// target, which a plain cast would wrap or truncate.
fn count(value: i64) -> Option<usize> {
    usize::try_from(value).ok()
}

fn check_raw_array(a: &RawArray, s: &RawSchema) -> Result<(), ArrowError> {
    // SAFETY: `check_schema` admitted this format: a live, NUL-terminated string.
    let format = unsafe { CStr::from_ptr(s.format) }.to_bytes();
    let window = count(a.offset).zip(count(a.length));
    let items = window.and_then(|(offset, length)| offset.checked_add(length)?.checked_add(1));
    let bytes = items.and_then(|n| n.checked_mul(item_bits(format))).map(|bits| bits.div_ceil(8));
    let (Some((offset, length)), Some(_)) = (window, bytes.filter(|&bytes| bytes <= isize::MAX as usize)) else {
        return malformed(format!("the offset ({}) and length ({}) are out of range", a.offset, a.length));
    };
    let Some(n_buffers) = count(a.n_buffers).filter(|&n| n == 0 || !a.buffers.is_null()) else {
        return malformed("the buffers are inconsistent".into());
    };
    // The format's buffer count first: no buffer is read before it is known to be one
    // of the format's (a `null` array has none, so it has no validity bitmap either).
    buffer_count(format, n_buffers)?;
    let bitmap = n_buffers > 0 && !buffer(a, 0).is_null();
    if a.null_count < -1 || a.null_count > a.length || (a.null_count > 0 && n_buffers > 0 && !bitmap) {
        return malformed(format!("a null count of {} for {} cells", a.null_count, a.length));
    }
    if a.null_count == 0 && bitmap {
        let nulls = window_nulls(a, offset, length);
        if nulls > 0 {
            return malformed(format!("a null count of 0 for a validity bitmap with {nulls} null cells"));
        }
    }
    buffer_contents(a, format, offset, offset + length, n_buffers)?;
    let Some(n_children) = count(a.n_children).filter(|&n| n == 0 || !a.children.is_null()) else {
        return malformed("the children are inconsistent".into());
    };
    if a.n_children != s.n_children {
        return malformed(format!("{} child arrays for {} child fields", a.n_children, s.n_children));
    }
    for i in 0..n_children {
        // SAFETY: a non-null `children` holds `n_children` pointers; `check_schema`
        // checked the schema's `n_children` child pointers, equally many.
        let (child, field) = unsafe { (a.children.add(i).read_unaligned(), *s.children.add(i)) };
        if child.is_null() {
            return malformed("a child array is null".into());
        }
        aligned_struct(child, "child array")?;
        // SAFETY: non-null, aligned child pointers point at the children's structs.
        let child = unsafe { &*child };
        check_raw_array(child, unsafe { &*field })?;
        if format == b"+s" {
            struct_window(a, child, i)?;
        }
    }
    aligned_struct(a.dictionary, "dictionary array")?;
    // SAFETY: non-null, aligned dictionary pointers point at the dictionaries' structs
    // (`check_schema` aligned the schema's).
    match unsafe { (a.dictionary.as_ref(), s.dictionary.as_ref()) } {
        (Some(dictionary), Some(values)) => check_raw_array(dictionary, values),
        (None, None) => Ok(()),
        (None, Some(_)) => malformed("a dictionary-encoded array has no dictionary".into()),
        (Some(_), None) => malformed("an array that is not dictionary-encoded has a dictionary".into()),
    }
}

/// The null cells of the array's window in its present validity bitmap.
fn window_nulls(a: &RawArray, offset: usize, length: usize) -> usize {
    // SAFETY: a present bitmap spans `offset + length` bits (the producer's contract),
    // an extent `check_raw_array` bounded.
    let bits = unsafe { std::slice::from_raw_parts(buffer(a, 0), (offset + length).div_ceil(8)) };
    length - UnalignedBitChunk::new(bits, offset, length).count_ones()
}

/// `p` — a foreign struct's address — is aligned for `T`, the one condition besides
/// presence for Rust to dereference it. A null pointer passes: each caller reports it
/// in its own terms.
pub(crate) fn aligned_struct<T>(p: *const T, what: &str) -> Result<(), ArrowError> {
    if p.is_aligned() {
        return Ok(());
    }
    Err(ArrowError::CDataInterface(format!(
        "the Arrow {what} struct at {p:p} is not aligned to {} bytes",
        std::mem::align_of::<T>()
    )))
}

/// A struct array's window `[offset, offset + length)` lies inside child `i`: a struct
/// is sliced into its children by that window (arrow-rs asserts on a short child, and
/// its own check compares the child with the length alone). Both arrays were admitted:
/// their lengths and the parent's window end are in range.
fn struct_window(a: &RawArray, child: &RawArray, i: usize) -> Result<(), ArrowError> {
    let end = a.offset as u64 + a.length as u64;
    if end > child.length as u64 {
        return malformed(format!("the window {}..{end} is outside child {i} of {} cells", a.offset, child.length));
    }
    Ok(())
}

/// An array has as many buffers as its (admitted) C format: a string view array (`vu`)
/// at least 3, the others exactly their layout's.
fn buffer_count(format: &[u8], n: usize) -> Result<(), ArrowError> {
    let want = match format {
        b"vu" if n >= 3 => return Ok(()),
        b"vu" => return malformed(format!("a 'vu' array has at least 3 buffers, got {n}")),
        b"n" => 0,
        b"+s" => 1,
        b"u" | b"U" => 3,
        _ => 2, // a validity bitmap and the values (a dictionary's keys)
    };
    if n != want {
        let format = String::from_utf8_lossy(format);
        return malformed(format!("a '{format}' array has {want} buffers, got {n}"));
    }
    Ok(())
}

/// The buffer contents arrow-rs's import reads before anything is validated, for the
/// two layouts that have them, over the array's window `offset..end`. A string array
/// (`u` / `U`): an aligned offsets buffer, whose last offset sizes the value buffer. A
/// string view array (`vu`): its variadic buffer sizes, aligned, each within an
/// `isize`, and every view of the window inside the data buffer it names, as far as the
/// declared sizes go.
fn buffer_contents(a: &RawArray, format: &[u8], offset: usize, end: usize, n_buffers: usize) -> Result<(), ArrowError> {
    match format {
        b"u" => string_offsets::<i32>(a, end, end > offset),
        b"U" => string_offsets::<i64>(a, end, end > offset),
        b"vu" => string_views(a, n_buffers, offset, end),
        _ => Ok(()),
    }
}

/// `p` is present and aligned to `align` bytes; `what` names the buffer.
fn aligned(p: *const u8, align: usize, what: &str) -> Result<(), ArrowError> {
    if p.is_null() {
        return malformed(format!("the {what} buffer is missing"));
    }
    if !(p as usize).is_multiple_of(align) {
        return malformed(format!("the {what} buffer is not aligned to {align} bytes"));
    }
    Ok(())
}

/// A string array's offsets buffer: present (it always spans `offset + 1` offsets),
/// aligned for an offset, and ending at an offset an `isize` holds — the offset
/// arrow-rs reads to size the value buffer of an array `with_cells` — behind which,
/// when it is not 0, the value buffer is present. An empty array's value buffer is
/// empty, whatever offset its window starts at, so it may be null.
fn string_offsets<O: OffsetSizeTrait>(a: &RawArray, end: usize, with_cells: bool) -> Result<(), ArrowError> {
    let offsets = buffer(a, 1);
    aligned(offsets, std::mem::align_of::<O>(), "offsets")?;
    // SAFETY: the buffer is aligned and spans `end + 1` offsets (the producer's
    // contract).
    let last = unsafe { *offsets.cast::<O>().add(end) };
    match last.to_isize().filter(|&offset| offset >= 0) {
        None => malformed(format!("the last offset ({last:?}) is out of range")),
        Some(last) if with_cells && last > 0 && buffer(a, 2).is_null() => malformed("the values buffer is missing".into()),
        Some(_) => Ok(()),
    }
}

/// A string view array (`vu`): validity, views, its data buffers, then an `i64` size
/// for each data buffer. The sizes buffer must be aligned (arrow-rs slices it as
/// `i64`s) and each size must fit in an `isize`; the views of the array's window must
/// name a counted data buffer and lie inside its declared size.
fn string_views(a: &RawArray, n_buffers: usize, start: usize, end: usize) -> Result<(), ArrowError> {
    let data = n_buffers - 3;
    let sizes = buffer(a, n_buffers - 1);
    if data > 0 {
        aligned(sizes, std::mem::align_of::<i64>(), "variadic buffer sizes")?;
    }
    // SAFETY: a present sizes buffer holds one `i64` per data buffer.
    let size = |i: usize| unsafe { sizes.cast::<i64>().add(i).read_unaligned() };
    for i in 0..data {
        let declared = size(i);
        if declared < 0 || declared > isize::MAX as i64 {
            return malformed(format!("data buffer {i} has a size of {declared}"));
        }
        if declared > 0 && buffer(a, 2 + i).is_null() {
            return malformed(format!("data buffer {i} is missing"));
        }
    }
    let views = buffer(a, 1);
    if end == 0 && views.is_null() {
        return Ok(()); // no view is declared
    }
    aligned(views, std::mem::align_of::<u128>(), "views")?;
    for i in start..end {
        // SAFETY: the views buffer is aligned and spans `offset + length` views.
        let view = unsafe { *views.cast::<u128>().add(i) };
        let len = view as u32;
        if len <= 12 {
            continue; // inline: the view holds its bytes
        }
        let (index, from) = ((view >> 64) as u32 as usize, (view >> 96) as u32 as u64);
        if index >= data {
            return malformed(format!("view {} names data buffer {index} of {data}", i - start));
        }
        let to = from + u64::from(len);
        if to > size(index) as u64 {
            return malformed(format!(
                "view {} ({from}..{to}) is outside data buffer {index} of {} bytes",
                i - start,
                size(index)
            ));
        }
    }
    Ok(())
}

/// Check imported C-Data in full once [`check_array`] admitted it and arrow-rs built
/// it, returning the data to import: layout, buffer sizes and the null count for every
/// array (children included), and values in full — except a string array's UTF-8,
/// which the volas string buffer checks itself on import: Arrow leaves a null slot's
/// bytes unspecified, while arrow-rs's full check would reject them. Its offsets are
/// still checked here (in range, monotonic), so nothing slices by a malformed offset.
///
/// An empty string array — a column, or a dictionary's values — holds nothing to read:
/// it is imported as the canonical empty array. A zero-length slice keeps its parent's
/// offset, which arrow-rs's import pairs with an empty value buffer and arrow-rs's
/// layout check of the array (or of the dictionary or struct holding it) refuses; all
/// building it reads — its buffers and their alignment — [`check_array`] admitted.
/// An array with children is rebuilt over its checked children, checked in full
/// (`build`: layout, nulls, values — a dictionary's keys against its values).
pub(crate) fn validate_imported(data: ArrayData) -> Result<ArrayData, ArrowError> {
    let dtype = data.data_type();
    if matches!(dtype, DataType::Utf8 | DataType::LargeUtf8) && data.is_empty() {
        return Ok(ArrayData::new_empty(dtype));
    }
    if !data.child_data().is_empty() {
        let children = data.child_data().iter().cloned().map(validate_imported).collect::<Result<Vec<_>, _>>()?;
        return data.into_builder().child_data(children).build();
    }
    data.validate()?;
    data.validate_nulls()?;
    match dtype {
        DataType::Utf8 => string_offsets_in_range::<i32>(&data)?,
        DataType::LargeUtf8 => string_offsets_in_range::<i64>(&data)?,
        _ => data.validate_values()?,
    }
    Ok(data)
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
    column_from_c_capsules_with(array, schema, ImportOptions::default())
}

/// Consume live capsule payloads with explicit options (ownership and memory budget).
///
/// # Safety
/// Payloads must satisfy `column_from_c_capsules`'s safety condition. For
/// `copy=false`, all producer aliases must remain immutable for the borrow lifetime.
pub unsafe fn column_from_c_capsules_with(
    array: *mut c_void,
    schema: *const c_void,
    options: ImportOptions,
) -> Result<Column, ArrowError> {
    ArrowInput::from_c_capsules(array, schema)?.into_column(options)
}

/// An Arrow array taken out of the two PyCapsule payload pointers of the
/// `__arrow_c_array__` protocol and validated, nothing of it materialized yet. Arrow
/// data is immutable, so what a copying import of it materializes
/// ([`ArrowInput::owned_bytes`]) is known, exactly, before anything is allocated.
pub struct ArrowInput(ArrayData);

impl ArrowInput {
    /// Move the array out of its capsule — leaving an empty (already-released) struct
    /// so the capsule's own destructor becomes a no-op — reading the schema, which its
    /// capsule still owns, and validate it.
    ///
    /// # Safety
    /// Payloads must satisfy `column_from_c_capsules`'s safety condition.
    pub unsafe fn from_c_capsules(array: *mut c_void, schema: *const c_void) -> Result<Self, ArrowError> {
        let (array, schema) = (array.cast::<FFI_ArrowArray>(), schema.cast::<FFI_ArrowSchema>());
        aligned_struct(array, "array")?;
        // A capsule pair may already have been consumed (by volas or another library):
        // a released struct's pointers dangle, so check `release` before reading either.
        if array.is_null() || (*array).is_released() {
            return Err(released("array"));
        }
        check_schema(schema, SchemaKind::Column)?;
        let (at, to) = (array as usize, schema as usize);
        if at < to.saturating_add(size_of::<FFI_ArrowSchema>()) && to < at.saturating_add(size_of::<FFI_ArrowArray>()) {
            return Err(ArrowError::CDataInterface("the Arrow array and schema structs overlap".into()));
        }
        // The array capsule is marked consumed only once the import has read the
        // schema: no write of volas's lands under a schema node while it is still read.
        let _consumed = Consumed(array);
        let array = std::ptr::read(array);
        check_array(&array, &*schema)?;
        Ok(Self(validate_imported(from_ffi(array, &*schema)?)?))
    }

    /// The array's rows.
    pub fn rows(&self) -> usize {
        self.0.len()
    }

    /// The bytes an import taking an owned snapshot ([`ImportOptions::copy`]) materializes.
    pub fn owned_bytes(&self) -> Result<u128, ArrowError> {
        crate::import::owned_bytes(&self.0)
    }

    /// Import the array, under the crate's ownership contract for `options.copy`.
    pub fn into_column(self, options: ImportOptions) -> Result<Column, ArrowError> {
        column_from_validated_data(self.0, options)
    }
}

/// Marks an array capsule consumed — an empty, released struct, so the capsule's own
/// destructor is a no-op — when dropped: once the import is done, or as it unwinds.
struct Consumed(*mut FFI_ArrowArray);

impl Drop for Consumed {
    fn drop(&mut self) {
        // SAFETY: the capsule's live, aligned array struct, whose contents were moved
        // into the import.
        unsafe { self.0.write(FFI_ArrowArray::empty()) }
    }
}

fn released(what: &str) -> ArrowError {
    ArrowError::CDataInterface(format!(
        "the Arrow {what} was already released (a capsule can be consumed only once)"
    ))
}

/// The head of the C ABI `ArrowSchema` struct (the Arrow C Data Interface spec's
/// stable layout): what must be checked before arrow-rs reads a foreign schema.
#[repr(C)]
pub(crate) struct RawSchema {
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
    /// A dictionary-encoded column's values.
    Values,
}

/// Check a live schema and admit only formats volas can import before Arrow
/// interprets the value buffers. The walk is bounded by the shape volas imports, so a
/// producer's pointer cycle cannot make it recurse: a stream is one struct envelope
/// whose children are columns; a column has no children and at most one dictionary,
/// whose values are a column with neither.
///
/// # Safety
/// `schema` is null or points to an `ArrowSchema` struct.
pub(crate) unsafe fn check_schema(
    schema: *const FFI_ArrowSchema,
    kind: SchemaKind,
) -> Result<(), ArrowError> {
    check_schema_fields(live_schema(schema)?, kind)
}

/// A foreign schema's root: present, aligned and not yet released.
///
/// # Safety
/// `schema` is null or points to an `ArrowSchema` struct that outlives `'a`.
pub(crate) unsafe fn live_schema<'a>(schema: *const FFI_ArrowSchema) -> Result<&'a RawSchema, ArrowError> {
    let s = schema.cast::<RawSchema>();
    aligned_struct(s, "schema")?;
    if s.is_null() || (*s).release.is_none() {
        return Err(released("schema"));
    }
    Ok(&*s)
}

fn malformed_schema(what: &str) -> ArrowError {
    ArrowError::CDataInterface(format!("malformed Arrow schema: {what}"))
}

/// One foreign schema node, read as far as the C Data Interface lets any reader go
/// before it interprets the format: a present UTF-8 format, a UTF-8 name when there is
/// one, a child count with its aligned slot list, and an aligned dictionary. The child
/// slots themselves are read one at a time by [`SchemaNode::child`].
pub(crate) struct SchemaNode<'a> {
    pub(crate) format: &'a str,
    pub(crate) name: Option<&'a str>,
    pub(crate) dictionary: Option<&'a RawSchema>,
    children: *mut *mut RawSchema,
    n_children: usize,
}

impl<'a> SchemaNode<'a> {
    /// # Safety
    /// `s` is a live `ArrowSchema` struct; its strings, slot list and dictionary
    /// outlive `'a`.
    pub(crate) unsafe fn read(s: &'a RawSchema) -> Result<Self, ArrowError> {
        let format = (!s.format.is_null())
            .then(|| CStr::from_ptr(s.format).to_str().ok())
            .flatten()
            .ok_or_else(|| malformed_schema("the format is missing or not UTF-8"))?;
        let name = match s.name.is_null() {
            true => None,
            false => Some(CStr::from_ptr(s.name).to_str().map_err(|_| malformed_schema("a field name is not UTF-8"))?),
        };
        let Some(n_children) = count(s.n_children).filter(|&n| n == 0 || !s.children.is_null()) else {
            return Err(malformed_schema("the children are inconsistent"));
        };
        if n_children > 0 {
            // arrow-rs reads the child slots as aligned pointers.
            aligned_struct(s.children, "child schema list")?;
        }
        let dictionary = match s.dictionary.is_null() {
            true => None,
            false => {
                aligned_struct(s.dictionary, "dictionary schema")?;
                Some(&*s.dictionary)
            }
        };
        Ok(Self { format, name, dictionary, children: s.children, n_children })
    }

    pub(crate) fn n_children(&self) -> usize {
        self.n_children
    }

    /// Child `i` (below [`Self::n_children`]): present and aligned.
    ///
    /// # Safety
    /// The node's `n_children` slots are live and the child outlives `'a`.
    pub(crate) unsafe fn child(&self, i: usize) -> Result<&'a RawSchema, ArrowError> {
        let child = *self.children.add(i);
        if child.is_null() {
            return Err(malformed_schema("a child schema is null"));
        }
        aligned_struct(child, "child schema")?;
        Ok(&*child)
    }
}

unsafe fn check_schema_fields(s: &RawSchema, kind: SchemaKind) -> Result<(), ArrowError> {
    let node = SchemaNode::read(s)?;
    let (format, dictionary) = (node.format, node.dictionary.is_some());
    match kind {
        SchemaKind::Values if dictionary => {
            return Err(malformed_schema("a dictionary's values are dictionary-encoded"));
        }
        SchemaKind::Column | SchemaKind::Values if !is_column_format(format, dictionary) => {
            return Err(ArrowError::NotYetImplemented(format!("unsupported Arrow column format {format:?}")));
        }
        SchemaKind::Stream if format != "+s" || dictionary => {
            return Err(ArrowError::CDataInterface(format!(
                "unsupported Arrow stream format {format:?}: expected a struct of columns"
            )));
        }
        _ => {}
    }
    if !matches!(kind, SchemaKind::Stream) && node.n_children() != 0 {
        return Err(malformed_schema(&format!("a column schema has no children, got {}", node.n_children())));
    }
    for i in 0..node.n_children() {
        check_schema_fields(node.child(i)?, SchemaKind::Column)?;
    }
    if let Some(values) = node.dictionary {
        check_schema_fields(values, SchemaKind::Values)?;
    }
    Ok(())
}

/// A stream schema's columns as fields: each child's name, type and nullability, all
/// volas reads. No metadata (the envelope's or a column's) is parsed: arrow-rs's
/// parser reserves an entry count the producer declares before reading any entry.
/// `schema` must have passed [`check_schema`] as a stream.
pub(crate) fn stream_fields(schema: &FFI_ArrowSchema) -> Result<Fields, ArrowError> {
    let fields = schema
        .children()
        .map(|c| Ok(Field::new(c.name().unwrap_or(""), DataType::try_from(c)?, c.nullable())))
        .collect::<Result<Vec<_>, ArrowError>>()?;
    Ok(fields.into())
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
    use crate::column_to_arrow;
    use arrow_array::Array;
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
        // a column has no children: only a stream's struct envelope does
        let stream = |s: &RawSchema| {
            // SAFETY: `s` is a live, fully initialised RawSchema.
            unsafe { check_schema((s as *const RawSchema).cast(), SchemaKind::Stream) }.unwrap_err().to_string()
        };
        let mut slots: [*mut RawSchema; 1] = [null_mut()];
        let mut null_child = raw(c"+s".as_ptr(), std::ptr::null());
        null_child.n_children = 1;
        null_child.children = slots.as_mut_ptr();
        assert!(stream(&null_child).contains("child schema is null"));
        let mut child = raw(bad, std::ptr::null());
        // SAFETY: `children` points at the live one-slot array above.
        unsafe { *null_child.children = &mut child };
        assert!(stream(&null_child).contains("format"));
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
            let result = unsafe { column_from_c_data_with(array, &schema, ImportOptions { copy: false, max_bytes: None }) };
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
            let owned = |dtype| crate::column_from_arrow_with(&arrow_array::new_empty_array(dtype), ImportOptions { copy: true, max_bytes: None }).is_ok();
            let imported = owned(&dtype);
            assert_eq!(is_column_format(&format, false), imported, "{dtype:?} ({format:?})");
            let keyed = DataType::Dictionary(Box::new(DataType::Int32), Box::new(dtype.clone()));
            let dictionary = owned(&keyed);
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
            let err = unsafe { column_from_c_data_with(array, &schema, ImportOptions { copy: true, max_bytes: None }) }.unwrap_err();
            assert!(err.to_string().contains("has 3 buffers, got 0"), "{err}");
            // the empty array a real producer exports is still read
            let whole = column_to_arrow(&Column::str(Vec::new())).unwrap();
            let (array, schema) = to_ffi(&whole.to_data()).unwrap();
            // SAFETY: a live, just-exported C-Data pair.
            assert_eq!(unsafe { column_from_c_data_with(array, &schema, ImportOptions { copy: true, max_bytes: None }) }.unwrap().len(), 0);
        }
    }

    /// `a` checked against a schema of its own shape: format `n` (no buffers) or `l`
    /// (two), and as many `n` children — and an `n` dictionary — as it has.
    fn check_shaped(a: &RawArray) -> Result<(), ArrowError> {
        let mut leaf = raw(c"n".as_ptr(), std::ptr::null());
        let leaf: *mut RawSchema = &mut leaf;
        let mut children = vec![leaf; a.n_children.max(0) as usize];
        let format = if a.n_buffers == 2 { c"l" } else { c"n" };
        let schema = RawSchema {
            n_children: a.n_children,
            children: children.as_mut_ptr(),
            dictionary: if a.dictionary.is_null() { null_mut() } else { leaf },
            ..raw(format.as_ptr(), std::ptr::null())
        };
        check_raw_array(a, &schema)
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
        let check = |a: &RawArray| match check_shaped(a) {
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
        // An `int64` ("l") window whose bit count passes `usize`, though its bytes would not.
        let mut slots = [std::ptr::null::<c_void>(); 2];
        let array = RawArray {
            length: (usize::MAX / 64) as i64,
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
        let error = check_shaped(&array).unwrap_err().to_string();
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
        unsafe { column_from_c_data_with(array, &schema, ImportOptions { copy: true, max_bytes: None }) }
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

#[cfg(test)]
#[path = "ffi/admission_tests.rs"]
mod admission_tests;
