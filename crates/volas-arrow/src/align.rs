//! Arrow data where it lies. Arrow aligns a buffer to the width of its items, at most
//! 8 bytes: the IPC format pads every buffer to 8 bytes, and a C-Data producer hands
//! over the layout it holds. A buffer below that alignment is malformed. Rust borrows a
//! typed slice only on its type's own alignment, which for a string view or a decimal
//! is 16 bytes, so an Arrow-valid buffer can lie where Rust cannot borrow it. Such a
//! buffer is read through checked byte views (never a typed slice) until the import,
//! once admitted, copies the live slice of it — the array's window, nothing outside
//! it — into aligned memory, recentring the array on that window.

use std::ptr::NonNull;

use arrow_buffer::{i256, Buffer};
use arrow_data::{layout, ArrayData, BufferSpec};
use arrow_schema::DataType;
use volas_core::budget::{
    try_alloc_exact_vec, try_push_exact_vec, KeepAlive, LeaseBag, MemoryReservation,
};
use volas_core::{Result, VolasError};

/// Malformed Arrow array error local to the alignment layer (keeps `align` a leaf module).
fn malformed<T>(what: String) -> Result<T> {
    Err(VolasError::Value(format!("malformed Arrow array: {what}")))
}

/// The widest alignment Arrow gives a buffer.
const ARROW_ALIGNMENT: usize = 8;

/// Buffer `what`, of `width`-byte items, at `p` — one arrow-rs reads before it builds
/// the array: present and on Arrow's alignment.
pub(crate) fn present(p: *const u8, width: usize, what: &str) -> Result<()> {
    if p.is_null() {
        return malformed(format!("the {what} buffer is missing"));
    }
    on_arrow_alignment(p as usize, width, what)
}

fn on_arrow_alignment(address: usize, width: usize, what: &str) -> Result<()> {
    let align = width.clamp(1, ARROW_ALIGNMENT);
    if address.is_multiple_of(align) {
        return Ok(());
    }
    malformed(format!(
        "the {what} buffer is not aligned to {align} bytes \
         (Arrow aligns a buffer to the width of its items, at most {ARROW_ALIGNMENT} bytes)"
    ))
}

/// Whether Rust borrows `buffer` where it lies, as `spec` reads it.
fn borrowable(buffer: &Buffer, spec: &BufferSpec) -> bool {
    match spec {
        BufferSpec::FixedWidth { alignment, .. } => (buffer.as_ptr() as usize).is_multiple_of(*alignment),
        _ => true,
    }
}

/// What reading `data` (its children with it) in place takes beyond Arrow's own
/// layout: `None` when Rust borrows every buffer where it lies, else the bytes of the
/// live slices the import copies first — the window of each buffer Arrow aligns but
/// Rust reads on a wider alignment. A buffer below Arrow's alignment is refused.
pub(crate) fn unborrowable(data: &ArrayData) -> Result<Option<u128>> {
    let mut copies = None;
    for (buffer, spec) in data.buffers().iter().zip(layout(data.data_type()).buffers) {
        let BufferSpec::FixedWidth { byte_width, .. } = spec else { continue };
        if borrowable(buffer, &spec) {
            continue;
        }
        on_arrow_alignment(buffer.as_ptr() as usize, byte_width, role(data.data_type()))?;
        let live = (data.len() as u128).saturating_mul(byte_width as u128);
        copies = Some(copies.unwrap_or(0u128).saturating_add(live));
    }
    for child in data.child_data() {
        if let Some(bytes) = unborrowable(child)? {
            copies = Some(copies.unwrap_or(0u128).saturating_add(bytes));
        }
    }
    Ok(copies)
}

/// The fixed-width buffer a refusal names.
fn role(dtype: &DataType) -> &'static str {
    match dtype {
        DataType::Dictionary(..) => "keys",
        DataType::Utf8 | DataType::LargeUtf8 => "offsets",
        DataType::Utf8View => "views",
        _ => "values",
    }
}

#[inline]
fn vec_cap_bytes<T>(vec: &Vec<T>) -> u64 {
    (vec.capacity() as u128)
        .saturating_mul(size_of::<T>() as u128)
        .min(u64::MAX as u128) as u64
}

/// Realigned `ArrayData` paired with the fallible AR7 keepalives owning its
/// aligned copies and the directory bytes reserved on the caller's reservation.
pub(crate) struct AlignedArrayData {
    // Field order is load-bearing (AR7 §5.2): `data` drops strictly BEFORE `keepalives`.
    pub(crate) data: ArrayData,
    pub(crate) keepalives: Vec<KeepAlive>,
    pub(crate) dir_bytes: u64,
}

/// `data` (its children with it) with the live slice of every buffer
/// [`unborrowable`] found copied into admitted aligned memory, every array
/// holding one recentred on its window. Validity keeps its window; a string view's data buffers
/// stay where they lie (its views name them by position, not by the array's window).
/// Nothing reads the result until the caller has validated it in full.
pub(crate) fn realigned(
    data: &ArrayData,
    res: &mut MemoryReservation,
) -> Result<AlignedArrayData> {
    let mut keepalives = Vec::<KeepAlive>::new();
    let mut dir_bytes = 0u64;
    match realigned_into(data, &mut keepalives, &mut dir_bytes, res) {
        Ok(aligned) => {
            dir_bytes = dir_bytes.saturating_add(vec_cap_bytes(&keepalives));
            Ok(AlignedArrayData {
                data: aligned,
                keepalives,
                dir_bytes,
            })
        }
        Err(err) => {
            let ka_bytes = vec_cap_bytes(&keepalives);
            drop(keepalives);
            res.shrink(dir_bytes.saturating_add(ka_bytes));
            Err(err)
        }
    }
}

fn realigned_into(
    data: &ArrayData,
    keepalives: &mut Vec<KeepAlive>,
    dir_bytes: &mut u64,
    res: &mut MemoryReservation,
) -> Result<ArrayData> {
    let mut children = try_alloc_exact_vec::<ArrayData>(
        data.child_data().len(),
        res,
        "Arrow alignment children",
    )?;
    *dir_bytes = dir_bytes.saturating_add(vec_cap_bytes(&children));
    for child in data.child_data() {
        let aligned = realigned_into(child, keepalives, dir_bytes, res)?;
        children.push(aligned);
    }
    let specs = layout(data.data_type()).buffers;
    let mut builder = data.clone().into_builder().child_data(children);
    if data
        .buffers()
        .iter()
        .zip(&specs)
        .any(|(buffer, spec)| !borrowable(buffer, spec))
    {
        let mut buffers = try_alloc_exact_vec::<Buffer>(
            data.buffers().len(),
            res,
            "Arrow alignment buffers",
        )?;
        *dir_bytes = dir_bytes.saturating_add(vec_cap_bytes(&buffers));
        for (i, buffer) in data.buffers().iter().enumerate() {
            let next = match specs.get(i) {
                // a string view's data buffers, or a string's values: named by content
                None | Some(BufferSpec::VariableWidth) => buffer.clone(),
                Some(spec @ &BufferSpec::FixedWidth { byte_width, alignment }) => {
                    let (start, bytes) = live_slice(buffer, data.offset(), data.len(), byte_width)?;
                    if borrowable(buffer, spec) {
                        buffer.slice_with_length(start, bytes)
                    } else {
                        copy(
                            &buffer.as_slice()[start..start + bytes],
                            byte_width,
                            alignment,
                            keepalives,
                            res,
                        )?
                    }
                }
                Some(spec) => {
                    return Err(VolasError::UnsupportedDType(format!(
                        "recentring a {:?} array with a {spec:?} buffer",
                        data.data_type()
                    )))
                }
            };
            buffers.push(next);
        }
        builder = builder.offset(0).buffers(buffers);
    }
    // SAFETY: the array is only moved here; the caller validates it in full before
    // anything reads it.
    Ok(unsafe { builder.build_unchecked() })
}

/// The byte range `(start, len)` of a fixed-width buffer's window: `len` items of
/// `width` bytes from item `offset`.
fn live_slice(buffer: &Buffer, offset: usize, len: usize, width: usize) -> Result<(usize, usize)> {
    let range = offset.checked_mul(width).zip(len.checked_mul(width));
    match range
        .filter(|&(start, bytes)| start.checked_add(bytes).is_some_and(|end| end <= buffer.len()))
    {
        Some(range) => Ok(range),
        None => malformed(format!(
            "the window of {len} items from item {offset} lies outside its {}-byte buffer",
            buffer.len()
        )),
    }
}

/// `bytes` — items `byte_width` wide — copied into a fresh allocation on `alignment`,
/// reserved on `res` and retained via a fallible AR7 [`KeepAlive`].
fn copy(
    bytes: &[u8],
    byte_width: usize,
    alignment: usize,
    keepalives: &mut Vec<KeepAlive>,
    res: &mut MemoryReservation,
) -> Result<Buffer> {
    const WORD: usize = size_of::<i128>();
    if alignment > align_of::<i128>() || !byte_width.is_multiple_of(WORD) {
        return Err(VolasError::UnsupportedDType(format!(
            "copying {byte_width}-byte items to a {alignment}-byte alignment"
        )));
    }
    let words_len = bytes.len() / WORD;
    let mut aligned = try_alloc_exact_vec::<i128>(words_len, res, "Arrow aligned values")?;
    for word in bytes.chunks_exact(WORD) {
        aligned.push(i128::from_ne_bytes(
            word.try_into().expect("a 16-byte word"),
        ));
    }
    let words_bytes = vec_cap_bytes(&aligned);
    let words_res = match res.carve_retained(words_bytes, "Arrow aligned values") {
        Ok(r) => r,
        Err(err) => {
            drop(aligned);
            res.shrink(words_bytes);
            return Err(err);
        }
    };
    let pointer = NonNull::new(aligned.as_ptr() as *mut u8).unwrap_or(NonNull::dangling());
    let keepalive = KeepAlive::try_from_reservation(
        aligned,
        words_res,
        LeaseBag::empty(),
        "Arrow aligned values",
    )?;
    try_push_exact_vec(keepalives, keepalive, res, "Arrow alignment keepalives")?;
    // SAFETY: `keepalive` owns the aligned `Vec<i128>` inside `AlignedArrayData` /
    // `ReadableArray` and outlives the temporary Arrow `Buffer` view.
    Ok(unsafe { crate::arrow_buffer_view(pointer, bytes.len()) })
}

/// Item `i` of `a`'s window in its first buffer, `W` bytes wide, read where it lies.
pub(crate) fn item<const W: usize>(a: &ArrayData, i: usize) -> Result<[u8; W]> {
    buffer_item(a.buffers().first(), a.offset(), i)
}

/// Item `i` in a fixed-width window beginning at `offset`.
pub(crate) fn buffer_item<const W: usize>(buffer: Option<&Buffer>, offset: usize, i: usize) -> Result<[u8; W]> {
    let at = offset.checked_add(i).and_then(|j| j.checked_mul(W));
    let bytes = at.and_then(|at| buffer?.as_slice().get(at..)?.first_chunk::<W>());
    match bytes {
        Some(bytes) => Ok(*bytes),
        None => malformed(format!("item {i} lies outside its buffer")),
    }
}

/// Bit `i` of `a`'s window in its first buffer (a bool array's values), read where
/// it lies.
pub(crate) fn bit(a: &ArrayData, i: usize) -> Result<bool> {
    let j = a.offset().checked_add(i);
    match j.and_then(|j| Some((a.buffers().first()?.as_slice().get(j / 8)?, j % 8))) {
        Some((byte, bit)) => Ok((byte >> bit) & 1 == 1),
        None => malformed(format!("bit {i} lies outside its buffer")),
    }
}

/// A `decimal256` item: two native 16-byte halves, the low one first.
pub(crate) fn decimal256(bytes: [u8; 32]) -> i256 {
    let (low, high) = bytes.split_at(16);
    i256::from_parts(
        u128::from_ne_bytes(low.try_into().expect("16 bytes")),
        i128::from_ne_bytes(high.try_into().expect("16 bytes")),
    )
}

/// Logical row `i` of `data`, through its dictionary keys, as the leaf array and the
/// leaf's own row; `None` for a missing key. Each key is read where it lies and
/// checked against its dictionary.
pub(crate) fn leaf_row(data: &ArrayData, i: usize) -> Result<Option<(&ArrayData, usize)>> {
    let (mut a, mut i) = (data, i);
    while let DataType::Dictionary(key, _) = a.data_type() {
        if a.is_null(i) {
            return Ok(None);
        }
        let Some(values) = a.child_data().first() else {
            return malformed("a dictionary-encoded array has no dictionary".into());
        };
        let k = key_at(a, key, i)?;
        match usize::try_from(k).ok().filter(|&k| k < values.len()) {
            Some(k) => (a, i) = (values, k),
            None => return malformed(format!("key {k} is outside a dictionary of {} values", values.len())),
        }
    }
    Ok(Some((a, i)))
}

fn key_at(a: &ArrayData, key: &DataType, i: usize) -> Result<i128> {
    macro_rules! key {
        ($ty:ty) => {
            <$ty>::from_ne_bytes(item(a, i)?) as i128
        };
    }
    Ok(match key {
        DataType::Int8 => key!(i8),
        DataType::Int16 => key!(i16),
        DataType::Int32 => key!(i32),
        DataType::Int64 => key!(i64),
        DataType::UInt8 => key!(u8),
        DataType::UInt16 => key!(u16),
        DataType::UInt32 => key!(u32),
        DataType::UInt64 => key!(u64),
        other => {
            return Err(VolasError::UnsupportedDType(format!(
                "dictionary keys of type {other:?}"
            )))
        }
    })
}

/// Decoded 16-byte Arrow `Utf8View` header.
#[derive(Clone, Copy)]
pub(crate) struct View {
    pub(crate) len: u32,
    pub(crate) prefix: [u8; 4],
    pub(crate) buf_index: u32,
    pub(crate) offset: u32,
}

impl View {
    pub(crate) const INLINE_LIMIT: usize = 12;

    pub(crate) fn decode(raw: [u8; 16]) -> Self {
        Self {
            len: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            prefix: [raw[4], raw[5], raw[6], raw[7]],
            buf_index: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            offset: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
        }
    }

    pub(crate) fn is_inline(self) -> bool {
        (self.len as usize) <= Self::INLINE_LIMIT
    }
}

/// Price the text of a string view column, including dictionary selections,
/// using the same checked window reads regardless of the views' alignment.
pub(crate) fn view_text_bytes(data: &ArrayData) -> Result<u128> {
    let mut text = 0u128;
    for i in 0..data.len() {
        if let Some((leaf, j)) = leaf_row(data, i)?.filter(|(leaf, j)| leaf.is_valid(*j)) {
            let view = View::decode(item::<16>(leaf, j)?);
            text = text.saturating_add(u128::from(view.len));
        }
    }
    Ok(text)
}
