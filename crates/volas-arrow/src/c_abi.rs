//! Acyclic C-ABI trust gate for Arrow C-Data and C-Stream layouts.
//!
//! Validates foreign `FFI_ArrowSchema` / `FFI_ArrowArray` structs before
//! arrow-rs reads them, validates imported `ArrayData` into [`Imported`], and
//! provides the single shared string-offset scanner.

use std::borrow::Cow;
use std::ffi::{c_char, c_void, CStr};

use arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::{make_array, ArrayRef, OffsetSizeTrait};
use arrow_buffer::bit_chunk_iterator::UnalignedBitChunk;
use arrow_data::ArrayData;
use arrow_schema::{ArrowError, DataType, Field, Fields};
use volas_core::budget::{try_alloc_exact_vec, KeepAlive, MemoryHold, MemoryReservation};
use volas_core::{Column, Result, VolasError};

use crate::align::{self, present, View};
use crate::arrow_error;

/// The C ABI `ArrowArray` struct (the Arrow C Data Interface spec's stable layout), as
/// `FFI_ArrowArray` wraps it field for field: what must be checked before arrow-rs
/// reads a foreign array.
#[repr(C)]
pub(crate) struct RawArray {
    pub(crate) length: i64,
    pub(crate) null_count: i64,
    pub(crate) offset: i64,
    pub(crate) n_buffers: i64,
    pub(crate) n_children: i64,
    pub(crate) buffers: *mut *const c_void,
    pub(crate) children: *mut *mut RawArray,
    pub(crate) dictionary: *mut RawArray,
    pub(crate) release: Option<unsafe extern "C" fn(*mut RawArray)>,
    pub(crate) private_data: *mut c_void,
}

/// The head of the C ABI `ArrowSchema` struct (the Arrow C Data Interface spec's
/// stable layout): what must be checked before arrow-rs reads a foreign schema.
#[repr(C)]
pub(crate) struct RawSchema {
    pub(crate) format: *const c_char,
    pub(crate) name: *const c_char,
    pub(crate) metadata: *const c_char,
    pub(crate) flags: i64,
    pub(crate) n_children: i64,
    pub(crate) children: *mut *mut RawSchema,
    pub(crate) dictionary: *mut RawSchema,
    pub(crate) release: Option<unsafe extern "C" fn(*mut RawSchema)>,
    pub(crate) private_data: *mut c_void,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SchemaKind {
    Column,
    Stream,
    /// A dictionary-encoded column's values.
    Values,
}

/// A validated readable `ArrayRef` paired with any fallible AR7 keepalives and
/// directory-capacity hold so debits stay live until the array drops (`V-08`, `V-11`).
pub(crate) struct ReadableArray {
    // Field order is load-bearing (AR7 §5.2): `array` drops strictly BEFORE
    // `_keepalives` and `_hold`.
    array: ArrayRef,
    _keepalives: Vec<KeepAlive>,
    _hold: MemoryHold,
}

impl std::ops::Deref for ReadableArray {
    type Target = ArrayRef;

    #[inline]
    fn deref(&self) -> &ArrayRef {
        &self.array
    }
}

/// One column of Arrow data an import reads.
pub(crate) struct Imported {
    // Field order is load-bearing: `inner` drops strictly BEFORE `_hold`.
    inner: ImportedKind,
    _hold: MemoryHold,
}

enum ImportedKind {
    /// Validated, with every buffer where Rust borrows it.
    Readable { array: ArrayRef, offsets_validated: bool },
    /// Valid Arrow whose layout puts a buffer where Rust cannot borrow it (a string
    /// view or a decimal on Arrow's 8-byte alignment, not Rust's 16): read through
    /// checked byte views until the admitted import copies its live slices, then
    /// validated and read as a copy.
    Unaligned { data: ArrayData },
}

impl Imported {
    pub(crate) fn from_readable(src: ArrayRef) -> Self {
        Self {
            inner: ImportedKind::Readable { array: src, offsets_validated: false },
            _hold: MemoryHold::empty(),
        }
    }

    pub(crate) fn from_unaligned(data: ArrayData) -> Self {
        Self {
            inner: ImportedKind::Unaligned { data },
            _hold: MemoryHold::empty(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        match &self.inner {
            ImportedKind::Readable { array, .. } => array.len(),
            ImportedKind::Unaligned { data } => data.len(),
        }
    }

    pub(crate) fn null_count(&self) -> usize {
        match &self.inner {
            ImportedKind::Readable { array, .. } => array.null_count(),
            ImportedKind::Unaligned { data } => data.null_count(),
        }
    }

    pub(crate) fn data_type(&self) -> &DataType {
        match &self.inner {
            ImportedKind::Readable { array, .. } => array.data_type(),
            ImportedKind::Unaligned { data } => data.data_type(),
        }
    }

    pub(crate) fn array(&self) -> Option<&ArrayRef> {
        match &self.inner {
            ImportedKind::Readable { array, .. } => Some(array),
            ImportedKind::Unaligned { .. } => None,
        }
    }

    pub(crate) fn offsets_validated(&self) -> bool {
        matches!(self.inner, ImportedKind::Readable { offsets_validated: true, .. })
    }

    pub(crate) fn unaligned_data(&self) -> Option<&ArrayData> {
        match &self.inner {
            ImportedKind::Readable { .. } => None,
            ImportedKind::Unaligned { data } => Some(data),
        }
    }

    pub(crate) fn alignment_bytes(&self) -> Result<u128> {
        match &self.inner {
            ImportedKind::Readable { .. } => Ok(0),
            ImportedKind::Unaligned { data } => Ok(align::unborrowable(data)?.unwrap_or(0)),
        }
    }

    pub(crate) fn data(&self) -> Cow<'_, ArrayData> {
        match &self.inner {
            ImportedKind::Readable { array, .. } => Cow::Owned(array.to_data()),
            ImportedKind::Unaligned { data } => Cow::Borrowed(data),
        }
    }

    /// Read in place, or realign the checked window on `res` before validating it.
    pub(crate) fn readable(&self, res: &mut MemoryReservation) -> Result<ReadableArray> {
        match &self.inner {
            ImportedKind::Readable { array, .. } => Ok(ReadableArray {
                array: array.clone(),
                _keepalives: Vec::new(),
                _hold: MemoryHold::empty(),
            }),
            ImportedKind::Unaligned { data } => {
                let align::AlignedArrayData { data, keepalives, mut dir_bytes } =
                    align::realigned(data, res)?;
                let validated = match validate_array_data_into(data, &mut dir_bytes, res) {
                    Ok(v) => v,
                    Err(err) => {
                        drop(keepalives);
                        res.shrink(dir_bytes);
                        return Err(err);
                    }
                };
                let hold = match res.carve_retained(dir_bytes, "Arrow alignment owners") {
                    Ok(carved) => carved
                        .into_hold()
                        .expect("MemoryReservation::into_hold is infallible"),
                    Err(err) => {
                        drop(validated);
                        drop(keepalives);
                        res.shrink(dir_bytes);
                        return Err(err);
                    }
                };
                Ok(ReadableArray { array: make_array(validated), _keepalives: keepalives, _hold: hold })
            }
        }
    }
}

pub(crate) fn malformed(msg: impl Into<String>) -> VolasError {
    VolasError::Value(format!("malformed Arrow array: {}", msg.into()))
}

pub(crate) fn released(what: &str) -> VolasError {
    VolasError::Value(format!(
        "the Arrow {what} was already released (a capsule can be consumed only once)"
    ))
}

/// A frame's columns as an export (or an export request) reads them: one name each.
pub(crate) fn named_columns(names: &[String], cols: &[Column]) -> Result<()> {
    if names.len() != cols.len() {
        return Err(VolasError::Value(format!(
            "{} names for {} columns",
            names.len(),
            cols.len()
        )));
    }
    Ok(())
}

/// Static layout properties for an admitted Arrow C-Data format string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FormatSpec {
    item_bits: usize,
    is_var_len: bool,
    pub(crate) dictionary_key: bool,
}

/// Single authoritative table mapping an Arrow C-Data format string to its
/// item width (for buffer-extent checks), whether it is variable-length text, and
/// whether it is admitted as a dictionary key format.
pub(crate) fn format_spec(format: &[u8]) -> Option<FormatSpec> {
    let fixed = |item_bits, dictionary_key| {
        Some(FormatSpec { item_bits, is_var_len: false, dictionary_key })
    };
    let var = |item_bits| Some(FormatSpec { item_bits, is_var_len: true, dictionary_key: false });
    match format {
        b"+s" | b"n" | b"b" => fixed(1, false),
        b"c" | b"C" => fixed(8, true),
        b"s" | b"S" => fixed(16, true),
        b"i" | b"I" => fixed(32, true),
        b"l" | b"L" => fixed(64, true),
        b"f" => fixed(32, false),
        b"g" => fixed(64, false),
        b"u" => var(32),
        b"U" => var(64),
        b"vu" => var(128),
        b"tdD" => fixed(32, false),
        b"tdm" => fixed(64, false),
        [b't', b's', b's' | b'm' | b'u' | b'n', b':', ..] => fixed(64, false),
        [b'd', b':', rest @ ..] => match rest.splitn(3, |&b| b == b',').nth(2) {
            None | Some(b"128") => fixed(128, false),
            Some(b"256") => fixed(256, false),
            Some(_) => None,
        },
        _ => None,
    }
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

/// A count or position the C ABI carries as an `i64`, as a `usize`.
pub(crate) fn count(value: i64) -> Option<usize> {
    usize::try_from(value).ok()
}

/// A foreign schema's root: present, aligned and not yet released.
///
/// # Safety
/// `schema` is null or points to an `ArrowSchema` struct that outlives `'a`.
pub(crate) unsafe fn live_schema<'a>(schema: *const FFI_ArrowSchema) -> Result<&'a RawSchema> {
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
/// before it interprets the format.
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

/// Check a live schema, returning whether it is a validated [`SchemaKind::Stream`]
/// (`+s` struct envelope) or [`SchemaKind::Column`].
///
/// # Safety
/// `schema` is null or points to an `ArrowSchema` struct.
pub(crate) unsafe fn check_schema(schema: *const FFI_ArrowSchema) -> Result<SchemaKind> {
    let root = live_schema(schema)?;
    let node = SchemaNode::read(root)?;
    let kind = if node.format == "+s" && node.dictionary.is_none() {
        SchemaKind::Stream
    } else {
        SchemaKind::Column
    };
    check_schema_fields(root, kind)?;
    Ok(kind)
}

/// Check a live schema against a specific expected [`SchemaKind`].
///
/// # Safety
/// `schema` is null or points to an `ArrowSchema` struct.
pub(crate) unsafe fn check_schema_kind(
    schema: *const FFI_ArrowSchema,
    kind: SchemaKind,
) -> Result<()> {
    check_schema_fields(live_schema(schema)?, kind)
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

pub(crate) fn is_column_format(format: &str, dictionary: bool) -> bool {
    format_spec(format.as_bytes()).is_some_and(|spec| {
        if dictionary {
            spec.dictionary_key
        } else {
            format != "+s"
        }
    })
}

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

/// Validate a foreign array before arrow-rs reads any of its fields or buffers.
/// `schema` must have passed [`check_schema`] / [`check_schema_kind`].
pub(crate) fn check_array(array: &FFI_ArrowArray, schema: &FFI_ArrowSchema) -> Result<()> {
    // SAFETY: `FFI_ArrowArray` / `FFI_ArrowSchema` are `#[repr(C)]` over exactly these
    // structs (the C-Data ABI).
    unsafe {
        check_raw_array(
            &*(array as *const FFI_ArrowArray).cast::<RawArray>(),
            &*(schema as *const FFI_ArrowSchema).cast::<RawSchema>(),
        )
    }
}

fn buffer(a: &RawArray, i: usize) -> *const u8 {
    // SAFETY: a non-null `buffers` holds `n_buffers` pointers (the producer's contract).
    unsafe { a.buffers.add(i).read_unaligned() }.cast()
}

pub(crate) fn check_raw_array(a: &RawArray, s: &RawSchema) -> Result<()> {
    // SAFETY: `check_schema` admitted this format: a live, NUL-terminated string.
    let format = unsafe { CStr::from_ptr(s.format) }.to_bytes();
    let Some(spec) = format_spec(format) else {
        return Err(malformed(format!(
            "unsupported Arrow format {:?}",
            String::from_utf8_lossy(format)
        )));
    };
    let window = count(a.offset).zip(count(a.length));
    let items = window.and_then(|(offset, length)| offset.checked_add(length)?.checked_add(1));
    let bytes = items
        .and_then(|n| n.checked_mul(spec.item_bits))
        .map(|bits| bits.div_ceil(8));
    let (Some((offset, length)), Some(_)) =
        (window, bytes.filter(|&bytes| bytes <= isize::MAX as usize))
    else {
        return Err(malformed(format!(
            "the offset ({}) and length ({}) are out of range",
            a.offset, a.length
        )));
    };
    let Some(n_buffers) = count(a.n_buffers).filter(|&n| n == 0 || !a.buffers.is_null()) else {
        return Err(malformed("the buffers are inconsistent"));
    };
    buffer_count(format, spec, n_buffers)?;
    let bitmap = n_buffers > 0 && !buffer(a, 0).is_null();
    if a.null_count < -1
        || a.null_count > a.length
        || (a.null_count > 0 && n_buffers > 0 && !bitmap)
    {
        return Err(malformed(format!(
            "a null count of {} for {} cells",
            a.null_count, a.length
        )));
    }
    if a.null_count == 0 && bitmap {
        let nulls = window_nulls(a, offset, length);
        if nulls > 0 {
            return Err(malformed(format!(
                "a null count of 0 for a validity bitmap with {nulls} null cells"
            )));
        }
    }
    buffer_contents(a, format, offset, offset + length, n_buffers)?;
    let Some(n_children) = count(a.n_children).filter(|&n| n == 0 || !a.children.is_null()) else {
        return Err(malformed("the children are inconsistent"));
    };
    if a.n_children != s.n_children {
        return Err(malformed(format!(
            "{} child arrays for {} child fields",
            a.n_children, s.n_children
        )));
    }
    for i in 0..n_children {
        // SAFETY: a non-null `children` holds `n_children` pointers; `check_schema`
        // checked the schema's `n_children` child pointers, equally many.
        let (child, field) = unsafe { (a.children.add(i).read_unaligned(), *s.children.add(i)) };
        if child.is_null() {
            return Err(malformed("a child array is null"));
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
    // SAFETY: non-null, aligned dictionary pointers point at the dictionaries' structs.
    match unsafe { (a.dictionary.as_ref(), s.dictionary.as_ref()) } {
        (Some(dictionary), Some(values)) => check_raw_array(dictionary, values),
        (None, None) => Ok(()),
        (None, Some(_)) => Err(malformed("a dictionary-encoded array has no dictionary")),
        (Some(_), None) => Err(malformed(
            "an array that is not dictionary-encoded has a dictionary",
        )),
    }
}

fn window_nulls(a: &RawArray, offset: usize, length: usize) -> usize {
    // SAFETY: a present bitmap spans `offset + length` bits (the producer's contract).
    let bits = unsafe { std::slice::from_raw_parts(buffer(a, 0), (offset + length).div_ceil(8)) };
    length - UnalignedBitChunk::new(bits, offset, length).count_ones()
}

fn struct_window(a: &RawArray, child: &RawArray, i: usize) -> Result<()> {
    let end = a.offset as u64 + a.length as u64;
    if end > child.length as u64 {
        return Err(malformed(format!(
            "the window {}..{end} is outside child {i} of {} cells",
            a.offset, child.length
        )));
    }
    Ok(())
}

fn buffer_count(format: &[u8], spec: FormatSpec, n: usize) -> Result<()> {
    if spec.is_var_len && spec.item_bits == 128 {
        return if n >= 3 {
            Ok(())
        } else {
            Err(malformed(format!("a 'vu' array has at least 3 buffers, got {n}")))
        };
    }
    let want = match (format, spec.is_var_len) {
        (b"n", _) => 0,
        (b"+s", _) => 1,
        (_, true) => 3,
        (_, false) => 2,
    };
    if n != want {
        let format = String::from_utf8_lossy(format);
        return Err(malformed(format!("a '{format}' array has {want} buffers, got {n}")));
    }
    Ok(())
}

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

fn string_offsets<O: OffsetSizeTrait>(a: &RawArray, end: usize, with_cells: bool) -> Result<()> {
    let offsets = buffer(a, 1);
    present(offsets, size_of::<O>(), "offsets")?;
    // SAFETY: the buffer is aligned and spans `end + 1` offsets (the producer's contract).
    let last = unsafe { *offsets.cast::<O>().add(end) };
    match last.to_isize().filter(|&offset| offset >= 0) {
        None => Err(malformed(format!("the last offset ({last:?}) is out of range"))),
        Some(last) if with_cells && last > 0 && buffer(a, 2).is_null() => {
            Err(malformed("the values buffer is missing"))
        }
        Some(_) => Ok(()),
    }
}

fn string_views(a: &RawArray, n_buffers: usize, start: usize, end: usize) -> Result<()> {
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
            return Err(malformed(format!("data buffer {i} has a size of {declared}")));
        }
        if declared > 0 && buffer(a, 2 + i).is_null() {
            return Err(malformed(format!("data buffer {i} is missing")));
        }
    }
    let views = buffer(a, 1);
    if end == 0 && views.is_null() {
        return Ok(());
    }
    present(views, size_of::<u128>(), "views")?;
    let validity = buffer(a, 0);
    let bits = (!validity.is_null()).then(|| {
        // SAFETY: a present validity bitmap spans `end` (`offset + length`) bits.
        unsafe { std::slice::from_raw_parts(validity, end.div_ceil(8)) }
    });
    for i in start..end {
        if let Some(bits) = bits {
            if (bits[i / 8] >> (i % 8)) & 1 == 0 {
                continue;
            }
        }
        // SAFETY: the views buffer spans `offset + length` 16-byte views; Arrow aligns to 8.
        let raw = unsafe { views.add(i * 16).cast::<[u8; 16]>().read_unaligned() };
        let view = View::decode(raw);
        if view.is_inline() {
            continue;
        }
        let index = view.buf_index as usize;
        let from = u64::from(view.offset);
        if index >= data {
            return Err(malformed(format!(
                "view {} names data buffer {index} of {data}",
                i - start
            )));
        }
        let to = from + u64::from(view.len);
        if to > size(index) as u64 {
            return Err(malformed(format!(
                "view {} ({from}..{to}) is outside data buffer {index} of {} bytes",
                i - start,
                size(index)
            )));
        }
    }
    Ok(())
}

/// Admit a foreign `ArrayData`: check Arrow alignment and validate immediately
/// when every buffer lies on Rust's required alignment, otherwise keep as
/// unaligned until the admitted import copies its live slices.
pub(crate) fn validate_imported(data: ArrayData, res: &mut MemoryReservation) -> Result<Imported> {
    if align::unborrowable(&data)?.is_some() {
        return Ok(Imported::from_unaligned(data));
    }
    let mut dir_bytes = 0u64;
    let validated = match validate_array_data_into(data, &mut dir_bytes, res) {
        Ok(v) => v,
        Err(err) => {
            res.shrink(dir_bytes);
            return Err(err);
        }
    };
    let hold = match res.carve_retained(dir_bytes, "Arrow validation owners") {
        Ok(carved) => carved
            .into_hold()
            .expect("MemoryReservation::into_hold is infallible"),
        Err(err) => {
            drop(validated);
            res.shrink(dir_bytes);
            return Err(err);
        }
    };
    Ok(Imported { inner: ImportedKind::Readable { array: make_array(validated), offsets_validated: true }, _hold: hold })
}

/// Check imported `ArrayData` in full once every buffer is borrowable in place,
/// funding any rebuilt child-data directory on `res` (`V-11`).
fn validate_array_data_into(
    data: ArrayData,
    dir_bytes: &mut u64,
    res: &mut MemoryReservation,
) -> Result<ArrayData> {
    let dtype = data.data_type();
    if matches!(dtype, DataType::Utf8 | DataType::LargeUtf8) && data.is_empty() {
        return Ok(ArrayData::new_empty(dtype));
    }
    if !data.child_data().is_empty() {
        let mut children = try_alloc_exact_vec::<ArrayData>(
            data.child_data().len(),
            res,
            "Arrow validation children",
        )?;
        let child_bytes = (children.capacity() as u128)
            .saturating_mul(size_of::<ArrayData>() as u128)
            .min(u64::MAX as u128) as u64;
        *dir_bytes = dir_bytes.saturating_add(child_bytes);
        for child in data.child_data() {
            children.push(validate_array_data_into(child.clone(), dir_bytes, res)?);
        }
        return data.into_builder().child_data(children).build().map_err(arrow_error);
    }
    data.validate().map_err(arrow_error)?;
    data.validate_nulls().map_err(arrow_error)?;
    match dtype {
        DataType::Utf8 => {
            let window =
                &data.buffers()[0].typed_data::<i32>()[data.offset()..=data.offset() + data.len()];
            validate_string_offsets(window, data.buffers()[1].len())?;
        }
        DataType::LargeUtf8 => {
            let window =
                &data.buffers()[0].typed_data::<i64>()[data.offset()..=data.offset() + data.len()];
            validate_string_offsets(window, data.buffers()[1].len())?;
        }
        DataType::Utf8View => string_views_valid(&data)?,
        _ => data.validate_values().map_err(arrow_error)?,
    }
    Ok(data)
}

/// Branchless SIMD-friendly monotonicity and bounds validator for Arrow string offsets.
/// Falls back to [`scan_string_offsets`] on error to report the exact offending index.
pub(crate) fn validate_string_offsets<O: OffsetSizeTrait>(offsets: &[O], limit: usize) -> Result<()> {
    let Some((&first, rest)) = offsets.split_first() else {
        return Ok(());
    };
    let last = *rest.last().unwrap_or(&first);
    if first.to_usize().is_some_and(|v| v <= limit) && last.to_usize().is_some_and(|v| v <= limit) {
        let mut out_of_order = 0u8;
        for (&prev, &cur) in offsets[..rest.len()].iter().zip(rest) {
            out_of_order |= u8::from(prev > cur);
        }
        if out_of_order == 0 {
            return Ok(());
        }
    }
    scan_string_offsets(offsets, limit, |_| false).map(|_| ())
}

/// Single-pass validator and byte-length counter for Arrow string offsets.
/// Checks that `offsets` are non-negative, monotonic, and within `limit`,
/// returning the sum of byte lengths for rows where `count_row(i)` is true.
pub(crate) fn scan_string_offsets<O: OffsetSizeTrait>(
    offsets: &[O],
    limit: usize,
    mut count_row: impl FnMut(usize) -> bool,
) -> Result<u128> {
    let mut total = 0u128;
    let mut prev = 0usize;
    for (i, o) in offsets.iter().enumerate() {
        let Some(cur) = o.to_usize().filter(|&v| v <= limit && (i == 0 || prev <= v)) else {
            return Err(VolasError::Value(format!(
                "invalid string buffer: offsets[{i}] ({o:?}) is outside range or not monotonic"
            )));
        };
        if i > 0 && count_row(i - 1) {
            total = total.saturating_add((cur - prev) as u128);
        }
        prev = cur;
    }
    Ok(total)
}

fn string_views_valid(data: &ArrayData) -> Result<()> {
    let raw = data.buffers()[0].as_slice();
    let start = data
        .offset()
        .checked_mul(16)
        .ok_or_else(|| malformed("views offset overflows usize"))?;
    let end = data
        .offset()
        .checked_add(data.len())
        .and_then(|n| n.checked_mul(16))
        .filter(|&e| e <= raw.len())
        .ok_or_else(|| {
            malformed(format!(
                "views window {}..+{} lies outside {}-byte buffer",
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

fn layout_vec_bytes<T>(cap: usize) -> u128 {
    (cap as u128).saturating_mul(size_of::<T>() as u128)
}

/// Shared byte formula for owned Arrow `Fields` storage.
fn schema_storage_bytes(width: usize, names: u128, type_bytes: u128) -> u128 {
    if width == 0 {
        return 0;
    }
    let arc_header = layout_vec_bytes::<usize>(2);
    arc_header
        .saturating_add(layout_vec_bytes::<Field>(width))
        .saturating_add(arc_header.saturating_mul(width as u128))
        .saturating_add(layout_vec_bytes::<arrow_schema::FieldRef>(width))
        .saturating_add(names)
        .saturating_add(type_bytes)
}

fn timezone_storage_bytes(zone: &str) -> u128 {
    if zone.is_empty() {
        0
    } else {
        layout_vec_bytes::<u8>(zone.len())
            .saturating_add(layout_vec_bytes::<usize>(3))
            .saturating_sub(1)
    }
}

fn dictionary_storage_bytes(child_bytes: u128) -> u128 {
    layout_vec_bytes::<DataType>(2).saturating_add(child_bytes)
}

/// Byte estimate for the owned `Fields` built from a stream's `FFI_ArrowSchema`.
pub(crate) fn stream_schema_storage(schema: &FFI_ArrowSchema) -> u128 {
    let width = schema.children().count();
    let names = schema
        .children()
        .map(|child| layout_vec_bytes::<u8>(child.name().map_or(0, str::len)))
        .fold(0u128, u128::saturating_add);
    let type_bytes = schema
        .children()
        .map(schema_type_storage)
        .fold(0u128, u128::saturating_add);
    schema_storage_bytes(width, names, type_bytes)
}

/// Byte estimate for the owned `Fields` of a materialized `arrow_schema::Schema`.
pub(crate) fn arrow_schema_storage(schema: &arrow_schema::Schema) -> u128 {
    let width = schema.fields().len();
    let names = schema
        .fields()
        .iter()
        .map(|field| layout_vec_bytes::<u8>(field.name().len()))
        .fold(0u128, u128::saturating_add);
    let type_bytes = schema
        .fields()
        .iter()
        .map(|field| arrow_type_storage(field.data_type()))
        .fold(0u128, u128::saturating_add);
    schema_storage_bytes(width, names, type_bytes)
}

fn schema_type_storage(schema: &FFI_ArrowSchema) -> u128 {
    let zone = schema
        .format()
        .strip_prefix("ts")
        .and_then(|format| format.split_once(':'))
        .map_or(0u128, |(_, zone)| timezone_storage_bytes(zone));
    let dictionary = schema
        .dictionary()
        .map_or(0u128, |child| dictionary_storage_bytes(schema_type_storage(child)));
    zone.saturating_add(dictionary)
}

fn arrow_type_storage(dtype: &DataType) -> u128 {
    match dtype {
        DataType::Timestamp(_, Some(zone)) => timezone_storage_bytes(zone),
        DataType::Dictionary(_, value) => dictionary_storage_bytes(arrow_type_storage(value)),
        _ => 0,
    }
}

/// Build a stream schema's `Fields` funded on `res`.
///
/// The caller must hold a reservation for [`stream_schema_storage`] on `res`
/// across this call so the constructed `Field` names, `DataType`s, and `Fields`
/// `Arc` remain funded without a drop-before-publish gap.
pub(crate) fn stream_fields_into(
    schema: &FFI_ArrowSchema,
    res: &mut MemoryReservation,
) -> Result<Fields> {
    let width = schema.children().count();
    if width == 0 {
        return Ok(Fields::empty());
    }
    let mut fields = try_alloc_exact_vec::<arrow_schema::FieldRef>(width, res, "Arrow schema fields")?;
    let scratch_bytes = (fields.capacity() as u128)
        .saturating_mul(size_of::<arrow_schema::FieldRef>() as u128)
        .min(u64::MAX as u128) as u64;
    for child in schema.children() {
        let dtype = match DataType::try_from(child).map_err(arrow_error) {
            Ok(dtype) => dtype,
            Err(err) => {
                drop(fields);
                res.shrink(scratch_bytes);
                return Err(err);
            }
        };
        fields.push(std::sync::Arc::new(Field::new(
            child.name().unwrap_or(""),
            dtype,
            child.nullable(),
        )));
    }
    let out: Fields = fields.into();
    res.shrink(scratch_bytes);
    Ok(out)
}
