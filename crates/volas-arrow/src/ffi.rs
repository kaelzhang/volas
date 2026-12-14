//! The Arrow **C-Data interface** for a `Column`: produce / consume the `FFI_Arrow*`
//! structs the PyCapsule protocol (`__arrow_c_array__`) moves across the boundary.
//! All arrow-rs use stays here — the Python layer only wraps these structs in capsules.

use std::ffi::{c_char, c_void, CStr};

use arrow_array::ffi::{from_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::OffsetSizeTrait;
use arrow_buffer::bit_chunk_iterator::UnalignedBitChunk;
use arrow_data::ArrayData;
use arrow_schema::{ArrowError, DataType, Field, Fields};
use volas_core::{Column, MemoryBudget, Result, TextCastPrice, VolasError};

use crate::align::{present, View};
use crate::arrow_error;
use crate::import::{column_from_imported_in_budget, map_max_bytes_error, Imported};
use crate::ImportOptions;

/// A column as the two owned Arrow C-Data structs (array + schema). The data buffer is
/// shared (no copy) — the structs carry a release callback that drops the keep-alive.
pub fn column_to_c_data(col: &Column) -> Result<(FFI_ArrowArray, FFI_ArrowSchema)> {
    let data = crate::export::column_to_data(col)?;
    let schema = FFI_ArrowSchema::try_from(&Field::new("", data.data_type().clone(), true))
        .map_err(arrow_error)?;
    Ok((FFI_ArrowArray::new(&data), schema))
}

/// Just the C-Data schema for a column (the `__arrow_c_schema__` half).
pub fn column_to_c_schema(col: &Column) -> Result<FFI_ArrowSchema> {
    FFI_ArrowSchema::try_from(&Field::new("", crate::export::arrow_type(col.dtype()), true))
        .map_err(arrow_error)
}

/// Static layout properties for an admitted Arrow C-Data format string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FormatSpec {
    pub item_bits: usize,
    pub dtype: Option<volas_core::DType>,
    pub is_var_len: bool,
    pub dictionary_key: bool,
}

/// Single authoritative table mapping an Arrow C-Data format string to its
/// item width (for buffer-extent checks), target volas `DType` (`None` for the
/// stream struct envelope `"+s"`), whether it is variable-length text, and
/// whether it is admitted as a dictionary key format.
pub(crate) fn format_spec(format: &[u8]) -> Option<FormatSpec> {
    use volas_core::DType;
    let fixed = |item_bits, dtype, dictionary_key| {
        Some(FormatSpec {
            item_bits,
            dtype: Some(dtype),
            is_var_len: false,
            dictionary_key,
        })
    };
    match format {
        b"+s" => Some(FormatSpec {
            item_bits: 1,
            dtype: None,
            is_var_len: false,
            dictionary_key: false,
        }),
        b"n" => fixed(1, DType::F64, false),
        b"b" => fixed(1, DType::Bool, false),
        b"c" | b"C" => fixed(8, DType::I64, true),
        b"s" | b"S" => fixed(16, DType::I64, true),
        b"i" => fixed(32, DType::I32, true),
        b"I" => fixed(32, DType::I64, true),
        b"l" | b"L" => fixed(64, DType::I64, true),
        b"f" => fixed(32, DType::F32, false),
        b"g" => fixed(64, DType::F64, false),
        b"u" => Some(FormatSpec {
            item_bits: 32,
            dtype: Some(DType::Utf8),
            is_var_len: true,
            dictionary_key: false,
        }),
        b"U" => Some(FormatSpec {
            item_bits: 64,
            dtype: Some(DType::Utf8),
            is_var_len: true,
            dictionary_key: false,
        }),
        b"vu" => Some(FormatSpec {
            item_bits: 128,
            dtype: Some(DType::Utf8),
            is_var_len: true,
            dictionary_key: false,
        }),
        b"tdD" => fixed(32, DType::Datetime, false),
        b"tdm" => fixed(64, DType::Datetime, false),
        [b't', b's', b's' | b'm' | b'u' | b'n', b':', ..] => fixed(64, DType::Datetime, false),
        [b'd', b':', rest @ ..] => {
            let mut parts = rest.splitn(3, |&b| b == b',');
            let width = parts.nth(2);
            match width {
                None | Some(b"128") => fixed(128, DType::F64, false),
                Some(b"256") => fixed(256, DType::F64, false),
                Some(_) => None,
            }
        }
        _ => None,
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
/// present, on Arrow's alignment, and naming sizes an `isize` holds (see
/// [`buffer_contents`]).
///
/// What no consumer of the C-Data interface can check is that the producer's memory
/// backs the extents those fields declare: a buffer shorter than its declared length
/// is the producer's fault, and reading it is undefined behaviour.
///
/// `schema` must have passed [`check_schema`].
pub(crate) fn check_array(
    array: &FFI_ArrowArray,
    schema: &FFI_ArrowSchema,
) -> Result<()> {
    // SAFETY: `FFI_ArrowArray` / `FFI_ArrowSchema` are `#[repr(C)]` over exactly these
    // structs (the C-Data ABI).
    unsafe {
        check_raw_array(
            &*(array as *const FFI_ArrowArray).cast::<RawArray>(),
            &*(schema as *const FFI_ArrowSchema).cast::<RawSchema>(),
        )
    }
}

pub(crate) fn malformed<T>(what: String) -> Result<T> {
    Err(VolasError::Value(format!("malformed Arrow array: {what}")))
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

fn check_raw_array(a: &RawArray, s: &RawSchema) -> Result<()> {
    // SAFETY: `check_schema` admitted this format: a live, NUL-terminated string.
    let format = unsafe { CStr::from_ptr(s.format) }.to_bytes();
    let Some(spec) = format_spec(format) else {
        return malformed(format!(
            "unsupported Arrow format {:?}",
            String::from_utf8_lossy(format)
        ));
    };
    let window = count(a.offset).zip(count(a.length));
    let items = window.and_then(|(offset, length)| offset.checked_add(length)?.checked_add(1));
    let bytes = items
        .and_then(|n| n.checked_mul(spec.item_bits))
        .map(|bits| bits.div_ceil(8));
    let (Some((offset, length)), Some(_)) =
        (window, bytes.filter(|&bytes| bytes <= isize::MAX as usize))
    else {
        return malformed(format!(
            "the offset ({}) and length ({}) are out of range",
            a.offset, a.length
        ));
    };
    let Some(n_buffers) = count(a.n_buffers).filter(|&n| n == 0 || !a.buffers.is_null()) else {
        return malformed("the buffers are inconsistent".into());
    };
    // The format's buffer count first: no buffer is read before it is known to be one
    // of the format's (a `null` array has none, so it has no validity bitmap either).
    buffer_count(format, spec, n_buffers)?;
    let bitmap = n_buffers > 0 && !buffer(a, 0).is_null();
    if a.null_count < -1
        || a.null_count > a.length
        || (a.null_count > 0 && n_buffers > 0 && !bitmap)
    {
        return malformed(format!(
            "a null count of {} for {} cells",
            a.null_count, a.length
        ));
    }
    if a.null_count == 0 && bitmap {
        let nulls = window_nulls(a, offset, length);
        if nulls > 0 {
            return malformed(format!(
                "a null count of 0 for a validity bitmap with {nulls} null cells"
            ));
        }
    }
    buffer_contents(a, format, offset, offset + length, n_buffers)?;
    let Some(n_children) = count(a.n_children).filter(|&n| n == 0 || !a.children.is_null()) else {
        return malformed("the children are inconsistent".into());
    };
    if a.n_children != s.n_children {
        return malformed(format!(
            "{} child arrays for {} child fields",
            a.n_children, s.n_children
        ));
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
        (Some(_), None) => {
            malformed("an array that is not dictionary-encoded has a dictionary".into())
        }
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
pub(crate) fn aligned_struct<T>(p: *const T, what: &str) -> Result<()> {
    if p.is_aligned() {
        return Ok(());
    }
    Err(VolasError::Value(format!(
        "the Arrow {what} struct at {p:p} is not aligned to {} bytes",
        std::mem::align_of::<T>()
    )))
}

/// A struct array's window `[offset, offset + length)` lies inside child `i`: a struct
/// is sliced into its children by that window (arrow-rs asserts on a short child, and
/// its own check compares the child with the length alone). Both arrays were admitted:
/// their lengths and the parent's window end are in range.
fn struct_window(a: &RawArray, child: &RawArray, i: usize) -> Result<()> {
    let end = a.offset as u64 + a.length as u64;
    if end > child.length as u64 {
        return malformed(format!(
            "the window {}..{end} is outside child {i} of {} cells",
            a.offset, child.length
        ));
    }
    Ok(())
}

/// An array has as many buffers as its (admitted) C format: a string view array (`vu`)
/// at least 3, the others exactly their layout's.
fn buffer_count(format: &[u8], spec: FormatSpec, n: usize) -> Result<()> {
    if spec.is_var_len && spec.item_bits == 128 {
        return if n >= 3 {
            Ok(())
        } else {
            malformed(format!("a 'vu' array has at least 3 buffers, got {n}"))
        };
    }
    let want = match (format, spec.is_var_len, spec.dtype) {
        (b"n", _, _) => 0,
        (_, _, None) => 1, // "+s"
        (_, true, _) => 3, // "u", "U"
        (_, false, Some(_)) => 2,
    };
    if n != want {
        let format = String::from_utf8_lossy(format);
        return malformed(format!("a '{format}' array has {want} buffers, got {n}"));
    }
    Ok(())
}

/// The buffer contents arrow-rs's import reads before anything is validated, for the
/// two layouts that have them, over the array's window `offset..end`. A string array
/// (`u` / `U`): an offsets buffer on Arrow's alignment, whose last offset sizes the
/// value buffer. A string view array (`vu`): its variadic buffer sizes, on Arrow's
/// alignment, each within an `isize`, and every view of the window inside the data
/// buffer it names, as far as the declared sizes go.
fn buffer_contents(
    a: &RawArray,
    format: &[u8],
    offset: usize,
    end: usize,
    n_buffers: usize,
) -> Result<()> {
    match format {
        b"u" => string_offsets::<i32>(a, end, end > offset),
        b"U" => string_offsets::<i64>(a, end, end > offset),
        b"vu" => string_views(a, n_buffers, offset, end),
        _ => Ok(()),
    }
}

/// A string array's offsets buffer: present (it always spans `offset + 1` offsets),
/// on Arrow's alignment for an offset (its width, which Rust's alignment of an offset
/// never exceeds), and ending at an offset an `isize` holds — the offset
/// arrow-rs reads to size the value buffer of an array `with_cells` — behind which,
/// when it is not 0, the value buffer is present. An empty array's value buffer is
/// empty, whatever offset its window starts at, so it may be null.
fn string_offsets<O: OffsetSizeTrait>(
    a: &RawArray,
    end: usize,
    with_cells: bool,
) -> Result<()> {
    let offsets = buffer(a, 1);
    present(offsets, size_of::<O>(), "offsets")?;
    // SAFETY: the buffer is aligned and spans `end + 1` offsets (the producer's
    // contract).
    let last = unsafe { *offsets.cast::<O>().add(end) };
    match last.to_isize().filter(|&offset| offset >= 0) {
        None => malformed(format!("the last offset ({last:?}) is out of range")),
        Some(last) if with_cells && last > 0 && buffer(a, 2).is_null() => {
            malformed("the values buffer is missing".into())
        }
        Some(_) => Ok(()),
    }
}

/// A string view array (`vu`): validity, views, its data buffers, then an `i64` size
/// for each data buffer. The sizes buffer must be on Arrow's alignment (arrow-rs slices
/// it as `i64`s, which Arrow's 8 bytes satisfy) and each size must fit in an `isize`;
/// the views of the array's window — 16 bytes each, on Arrow's 8-byte alignment, so
/// read unaligned — must name a counted data buffer and lie inside its declared size.
fn string_views(
    a: &RawArray,
    n_buffers: usize,
    start: usize,
    end: usize,
) -> Result<()> {
    let data = n_buffers - 3;
    let sizes = buffer(a, n_buffers - 1);
    if data > 0 {
        present(sizes, size_of::<i64>(), "variadic buffer sizes")?;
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
    present(views, size_of::<u128>(), "views")?;
    let validity = buffer(a, 0);
    let bits = (!validity.is_null()).then(|| {
        // SAFETY: a present validity bitmap spans `end` (`offset + length`) bits,
        // an extent `check_raw_array` bounded.
        unsafe { std::slice::from_raw_parts(validity, end.div_ceil(8)) }
    });
    for i in start..end {
        if let Some(bits) = bits {
            if (bits[i / 8] >> (i % 8)) & 1 == 0 {
                // The Arrow columnar format leaves null slots' view bytes unspecified.
                continue;
            }
        }
        // SAFETY: the views buffer spans `offset + length` 16-byte views; Arrow
        // aligns it to 8 bytes, not 16.
        let raw = unsafe { views.add(i * 16).cast::<[u8; 16]>().read_unaligned() };
        let view = View::decode(raw);
        if view.is_inline() {
            continue; // inline: the view holds its bytes
        }
        let index = view.buf_index as usize;
        let from = u64::from(view.offset);
        if index >= data {
            return malformed(format!(
                "view {} names data buffer {index} of {data}",
                i - start
            ));
        }
        let to = from + u64::from(view.len);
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

/// Check imported C-Data in full once [`check_array`] admitted it, arrow-rs built it
/// and Rust can read every buffer where it lies (see [`Imported::foreign`]), returning
/// the data to import: layout, buffer sizes and the null count for every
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
pub(crate) fn validate_imported(data: ArrayData) -> Result<ArrayData> {
    let dtype = data.data_type();
    if matches!(dtype, DataType::Utf8 | DataType::LargeUtf8) && data.is_empty() {
        return Ok(ArrayData::new_empty(dtype));
    }
    if !data.child_data().is_empty() {
        let children = data
            .child_data()
            .iter()
            .cloned()
            .map(validate_imported)
            .collect::<Result<Vec<_>>>()?;
        return data.into_builder().child_data(children).build().map_err(arrow_error);
    }
    data.validate().map_err(arrow_error)?;
    data.validate_nulls().map_err(arrow_error)?;
    match dtype {
        DataType::Utf8 => string_offsets_in_range::<i32>(&data)?,
        DataType::LargeUtf8 => string_offsets_in_range::<i64>(&data)?,
        DataType::Utf8View => string_views_valid(&data)?,
        _ => data.validate_values().map_err(arrow_error)?,
    }
    Ok(data)
}

/// Every non-null view in a `Utf8View` array's window references valid UTF-8
/// inside its inline payload or a declared data buffer; null slots are skipped
/// because the Arrow columnar format leaves their view bytes unspecified.
fn string_views_valid(data: &ArrayData) -> Result<()> {
    let raw = data.buffers()[0].as_slice();
    let start = data
        .offset()
        .checked_mul(16)
        .ok_or_else(|| VolasError::Value("malformed Arrow array: views offset overflows usize".into()))?;
    let end = data
        .offset()
        .checked_add(data.len())
        .and_then(|n| n.checked_mul(16))
        .filter(|&e| e <= raw.len())
        .ok_or_else(|| {
            VolasError::Value(format!(
                "malformed Arrow array: views window {}..+{} lies outside {}-byte buffer",
                data.offset(),
                data.len(),
                raw.len()
            ))
        })?;
    let views = raw[start..end].chunks_exact(16);
    let data_buffers = &data.buffers()[1..];
    for (i, chunk) in views.enumerate() {
        if data.is_null(i) {
            continue;
        }
        let bytes: [u8; 16] = chunk.try_into().expect("16-byte view chunk");
        let decoded = View::decode(bytes);
        let len = decoded.len as usize;
        let payload = if decoded.is_inline() {
            &bytes[4..4 + len]
        } else {
            let buf_idx = decoded.buf_index as usize;
            let offset = decoded.offset as usize;
            let buf = data_buffers.get(buf_idx).ok_or_else(|| {
                VolasError::Value(format!(
                    "Invalid buffer index at {i}: got index {buf_idx} but only has {} buffers",
                    data_buffers.len()
                ))
            })?;
            let end = offset.checked_add(len).filter(|&e| e <= buf.len()).ok_or_else(|| {
                VolasError::Value(format!(
                    "Invalid view range at {i}: {offset}..+{len} outside buffer {buf_idx} of {} bytes",
                    buf.len()
                ))
            })?;
            let slice = &buf.as_slice()[offset..end];
            if decoded.prefix != slice[..4] {
                return Err(VolasError::Value(format!(
                    "Mismatch between embedded prefix and data at {i}"
                )));
            }
            slice
        };
        if std::str::from_utf8(payload).is_err() {
            return Err(VolasError::Value(format!(
                "Invalid UTF-8 sequence at {i}"
            )));
        }
    }
    Ok(())
}

/// A string array's offsets (its `len + 1` window) are monotonic and inside the value
/// buffer. Assumes `validate()` passed (the offset buffer holds the window).
fn string_offsets_in_range<O: OffsetSizeTrait>(data: &ArrayData) -> Result<()> {
    let window = &data.buffers()[0].typed_data::<O>()[data.offset()..=data.offset() + data.len()];
    let limit = data.buffers()[1].len();
    let mut prev = 0usize;
    for (i, o) in window.iter().enumerate() {
        match o.to_usize() {
            Some(o) if o <= limit && (i == 0 || prev <= o) => prev = o,
            _ => {
                return Err(VolasError::Value(format!(
                    "invalid string buffer: offset {i} ({o:?}) is out of range or not monotonic"
                )))
            }
        }
    }
    Ok(())
}

/// Consume live capsule payloads with explicit options (ownership and memory budget).
///
/// # Safety
/// `array` / `schema` must be the live capsule payloads of a valid C-Data pair
/// (named `"arrow_array"` / `"arrow_schema"`), not yet consumed. For `copy=false`,
/// all producer aliases must remain immutable for the borrow lifetime.
#[cfg(test)]
pub(crate) unsafe fn column_from_c_capsules_with(
    array: *mut c_void,
    schema: *const c_void,
    options: ImportOptions,
) -> Result<Column> {
    ArrowInput::from_c_capsules(array, schema)?.into_column(options)
}

/// Consume live capsule payloads into a `Column`, charging directly against
/// `budget` and reporting its real cap (ignoring `options.max_bytes`).
///
/// # Safety
/// `array` / `schema` must be the live capsule payloads of a valid C-Data pair
/// (named `"arrow_array"` / `"arrow_schema"`), not yet consumed. For `copy=false`,
/// all producer aliases must remain immutable for the borrow lifetime.
pub unsafe fn column_from_c_capsules_in_budget(
    array: *mut c_void,
    schema: *const c_void,
    options: ImportOptions,
    budget: &mut MemoryBudget,
) -> Result<Column> {
    ArrowInput::from_c_capsules(array, schema)?.into_column_in_budget(options, budget)
}

/// An Arrow array taken out of the two PyCapsule payload pointers of the
/// `__arrow_c_array__` protocol and admitted, nothing of it materialized yet. Arrow
/// data is immutable, so what an import of it materializes ([`ArrowInput::import_bytes`])
/// and what casting the result to `str` writes ([`ArrowInput::text_cast_price`]) are
/// known, exactly, before anything is allocated.
pub struct ArrowInput {
    imported: Imported,
    dtype: volas_core::DType,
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
    check_schema(schema, SchemaKind::Column)?;
    let node = SchemaNode::read(live_schema(schema)?)?;
    let leaf = match node.dictionary {
        Some(values) => SchemaNode::read(values)?,
        None => node,
    };
    format_spec(leaf.format.as_bytes())
        .and_then(|spec| spec.dtype)
        .ok_or_else(|| {
            VolasError::UnsupportedDType(format!(
                "unsupported Arrow column format {:?}",
                leaf.format
            ))
        })
}

impl ArrowInput {
    /// Move the array out of its capsule — leaving an empty (already-released) struct
    /// so the capsule's own destructor becomes a no-op — reading the schema, which its
    /// capsule still owns, and admit it: validated, or, where Rust cannot borrow an
    /// Arrow-aligned buffer in place, read through checked byte views until its import
    /// copies it.
    ///
    /// # Safety
    /// `array` / `schema` must be the live capsule payloads of a valid C-Data pair
    /// (named `"arrow_array"` / `"arrow_schema"`), not yet consumed. For `copy=false`,
    /// all producer aliases must remain immutable for the borrow lifetime.
    pub unsafe fn from_c_capsules(
        array: *mut c_void,
        schema: *const c_void,
    ) -> Result<Self> {
        let (array, schema) = (
            array.cast::<FFI_ArrowArray>(),
            schema.cast::<FFI_ArrowSchema>(),
        );
        aligned_struct(array, "array")?;
        // A capsule pair may already have been consumed (by volas or another library):
        // a released struct's pointers dangle, so check `release` before reading either.
        if array.is_null() || (*array).is_released() {
            return Err(released("array"));
        }
        let dtype = schema_dtype(schema)?;
        let (at, to) = (array as usize, schema as usize);
        if at < to.saturating_add(size_of::<FFI_ArrowSchema>())
            && to < at.saturating_add(size_of::<FFI_ArrowArray>())
        {
            return Err(VolasError::Value(
                "the Arrow array and schema structs overlap".into(),
            ));
        }
        // The array capsule is marked consumed only once the import has read the
        // schema: no write of volas's lands under a schema node while it is still read.
        let _consumed = Consumed(array);
        let array = std::ptr::read(array);
        check_array(&array, &*schema)?;
        Ok(Self {
            imported: Imported::foreign(from_ffi(array, &*schema).map_err(arrow_error)?)?,
            dtype,
        })
    }

    /// The array's rows.
    pub fn rows(&self) -> usize {
        self.imported.len()
    }

    /// The volas dtype this admitted Arrow column imports as (derived from `format_spec`).
    pub fn dtype(&self) -> volas_core::DType {
        self.dtype
    }

    pub(crate) fn imported(&self) -> &Imported {
        &self.imported
    }

    /// What importing the array under `options` takes: `(peak, retained)`. The peak
    /// adds to the retained column the live slices of buffers Rust cannot borrow where
    /// they lie, which the import copies first and releases with the import.
    pub fn import_bytes(&self, options: ImportOptions) -> Result<(u128, u128)> {
        crate::import::import_bytes(std::slice::from_ref(&self.imported), options)
    }

    /// The exact price of casting the imported column to `str`, read from the Arrow
    /// values as the import normalizes them; `None` for a text column, which that cast
    /// keeps.
    pub fn text_cast_price(
        &self,
        mode: volas_core::FloatNaNMode,
    ) -> Result<Option<TextCastPrice>> {
        crate::import::text_cast_price(&self.imported, mode)
    }

    /// Import the array, under the crate's ownership contract for `options.copy`.
    pub fn into_column(self, options: ImportOptions) -> Result<Column> {
        let mut budget = MemoryBudget::with_cap(options.max_bytes);
        self.into_column_in_budget(options, &mut budget)
            .map_err(|error| map_max_bytes_error(&budget, error))
    }

    /// Import the array under the crate's ownership contract for `options.copy`,
    /// charging directly against `budget` and reporting its real cap (ignoring
    /// `options.max_bytes`).
    pub fn into_column_in_budget(
        self,
        options: ImportOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        column_from_imported_in_budget(self.imported, options, budget)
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

fn released(what: &str) -> VolasError {
    VolasError::Value(format!(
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
) -> Result<()> {
    check_schema_fields(live_schema(schema)?, kind)
}

/// A foreign schema's root: present, aligned and not yet released.
///
/// # Safety
/// `schema` is null or points to an `ArrowSchema` struct that outlives `'a`.
pub(crate) unsafe fn live_schema<'a>(
    schema: *const FFI_ArrowSchema,
) -> Result<&'a RawSchema> {
    let s = schema.cast::<RawSchema>();
    aligned_struct(s, "schema")?;
    if s.is_null() || (*s).release.is_none() {
        return Err(released("schema"));
    }
    Ok(&*s)
}

fn malformed_schema(what: &str) -> VolasError {
    VolasError::Value(format!("malformed Arrow schema: {what}"))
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
    pub(crate) unsafe fn read(s: &'a RawSchema) -> Result<Self> {
        let format = (!s.format.is_null())
            .then(|| CStr::from_ptr(s.format).to_str().ok())
            .flatten()
            .ok_or_else(|| malformed_schema("the format is missing or not UTF-8"))?;
        let name = match s.name.is_null() {
            true => None,
            false => Some(
                CStr::from_ptr(s.name)
                    .to_str()
                    .map_err(|_| malformed_schema("a field name is not UTF-8"))?,
            ),
        };
        let Some(n_children) = count(s.n_children).filter(|&n| n == 0 || !s.children.is_null())
        else {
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
        Ok(Self {
            format,
            name,
            dictionary,
            children: s.children,
            n_children,
        })
    }

    pub(crate) fn n_children(&self) -> usize {
        self.n_children
    }

    /// Child `i` (below [`Self::n_children`]): present and aligned.
    ///
    /// # Safety
    /// The node's `n_children` slots are live and the child outlives `'a`.
    pub(crate) unsafe fn child(&self, i: usize) -> Result<&'a RawSchema> {
        let child = *self.children.add(i);
        if child.is_null() {
            return Err(malformed_schema("a child schema is null"));
        }
        aligned_struct(child, "child schema")?;
        Ok(&*child)
    }
}

unsafe fn check_schema_fields(s: &RawSchema, kind: SchemaKind) -> Result<()> {
    let node = SchemaNode::read(s)?;
    let (format, dictionary) = (node.format, node.dictionary.is_some());
    match kind {
        SchemaKind::Values if dictionary => {
            return Err(malformed_schema(
                "a dictionary's values are dictionary-encoded",
            ));
        }
        SchemaKind::Column | SchemaKind::Values if !is_column_format(format, dictionary) => {
            return Err(VolasError::UnsupportedDType(format!(
                "unsupported Arrow column format {format:?}"
            )));
        }
        SchemaKind::Stream if format != "+s" || dictionary => {
            return Err(VolasError::Value(format!(
                "unsupported Arrow stream format {format:?}: expected a struct of columns"
            )));
        }
        _ => {}
    }
    if let Some(parameters) = format.strip_prefix("d:") {
        decimal_parameters(format, parameters)?;
    }
    if !matches!(kind, SchemaKind::Stream) && node.n_children() != 0 {
        return Err(malformed_schema(&format!(
            "a column schema has no children, got {}",
            node.n_children()
        )));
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
pub(crate) fn stream_fields(schema: &FFI_ArrowSchema) -> Result<Fields> {
    let fields = schema
        .children()
        .map(|c| {
            Ok(Field::new(
                c.name().unwrap_or(""),
                DataType::try_from(c).map_err(arrow_error)?,
                c.nullable(),
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(fields.into())
}

fn is_column_format(format: &str, dictionary: bool) -> bool {
    format_spec(format.as_bytes()).is_some_and(|spec| {
        if dictionary {
            spec.dictionary_key
        } else {
            spec.dtype.is_some()
        }
    })
}

/// A decimal format's `precision,scale[,width]`, held to Arrow's rules before any of
/// its values is read: an integer precision from 1 to the width's maximum — 38 digits
/// for 128 bits, the width a format may omit, and 76 for 256 — and an integer scale
/// up to that maximum which, when positive, does not pass the precision. A negative
/// scale is a valid one. Another width is not one volas imports.
fn decimal_parameters(format: &str, parameters: &str) -> Result<()> {
    use arrow_array::types::{
        validate_decimal_precision_and_scale, Decimal128Type, Decimal256Type,
    };
    let invalid = |why: String| malformed_schema(&format!("decimal format {format:?}: {why}"));
    let mut parts = parameters.splitn(3, ',');
    let Some(precision) = parts.next().and_then(|p| p.parse::<u8>().ok()) else {
        return Err(invalid(
            "its precision is not an integer from 0 to 255".into(),
        ));
    };
    let Some(scale) = parts.next().and_then(|s| s.parse::<i8>().ok()) else {
        return Err(invalid(
            "its scale is not an integer from -128 to 127".into(),
        ));
    };
    let rule = match parts.next() {
        None | Some("128") => {
            validate_decimal_precision_and_scale::<Decimal128Type>(precision, scale)
        }
        Some("256") => validate_decimal_precision_and_scale::<Decimal256Type>(precision, scale),
        Some(_) => {
            return Err(VolasError::UnsupportedDType(format!(
                "unsupported Arrow column format {format:?}"
            )))
        }
    };
    rule.map_err(|error| match error {
        ArrowError::InvalidArgumentError(why) => invalid(why),
        other => invalid(other.to_string()),
    })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "ffi/admission_tests.rs"]
mod admission_tests;
