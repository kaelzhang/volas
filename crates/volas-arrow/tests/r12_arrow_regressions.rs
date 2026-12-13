use std::ffi::c_void;
use std::ptr::{null, null_mut};

use arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
use arrow_schema::DataType;
use volas_arrow::{column_from_c_capsules_with, ImportOptions};
use volas_core::{DType, VolasError};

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

#[repr(C, align(16))]
struct AlignedViews<const N: usize>([u8; N]);

unsafe extern "C" fn release_array(array: *mut RawArray) {
    // SAFETY: called by the consumer on the live struct being released.
    unsafe { (*array).release = None };
}

fn make_inline_view(text: &[u8]) -> [u8; 16] {
    assert!(text.len() <= 12);
    let mut v = [0u8; 16];
    v[..4].copy_from_slice(&(text.len() as u32).to_le_bytes());
    v[4..4 + text.len()].copy_from_slice(text);
    v
}

fn make_outline_view(len: u32, prefix: &[u8; 4], buf_index: u32, offset: u32) -> [u8; 16] {
    let mut v = [0u8; 16];
    v[..4].copy_from_slice(&len.to_le_bytes());
    v[4..8].copy_from_slice(prefix);
    v[8..12].copy_from_slice(&buf_index.to_le_bytes());
    v[12..16].copy_from_slice(&offset.to_le_bytes());
    v
}

fn import_utf8_view(
    length: i64,
    null_count: i64,
    offset: i64,
    buffers: &mut [*const c_void],
) -> volas_core::Result<volas_core::Column> {
    let raw = RawArray {
        length,
        null_count,
        offset,
        n_buffers: buffers.len() as i64,
        n_children: 0,
        buffers: buffers.as_mut_ptr(),
        children: null_mut(),
        dictionary: null_mut(),
        release: Some(release_array),
        private_data: null_mut(),
    };
    // SAFETY: `RawArray` matches `FFI_ArrowArray`'s C ABI layout; backing buffers outlive import.
    let mut ffi_array = unsafe { std::mem::transmute::<RawArray, FFI_ArrowArray>(raw) };
    let ffi_schema = FFI_ArrowSchema::try_from(&DataType::Utf8View).unwrap();

    // SAFETY: live C-Data pair with valid backing buffers.
    unsafe {
        column_from_c_capsules_with(
            (&mut ffi_array as *mut FFI_ArrowArray).cast(),
            (&ffi_schema as *const FFI_ArrowSchema).cast(),
            ImportOptions { copy: true, ..ImportOptions::default() },
        )
    }
}

/// `string_views_valid` must decode raw 16-byte view headers via native-endian
/// `u128::to_ne_bytes()` (never `to_le_bytes()`, which reverses bytes on big-endian hosts).
#[test]
fn string_views_valid_uses_native_endian_byte_decoding() {
    let ffi_src = include_str!("../src/ffi.rs");
    let (_, after_sig) = ffi_src
        .split_once("fn string_views_valid(")
        .expect("string_views_valid function must exist in ffi.rs");
    let body = after_sig
        .split_once("\nfn ")
        .map_or(after_sig, |(head, _)| head);
    assert!(
        !body.contains("to_le_bytes()"),
        "string_views_valid must not call to_le_bytes() on host-endian u128"
    );
    assert!(
        body.contains("to_ne_bytes()"),
        "string_views_valid must decode u128 views via to_ne_bytes()"
    );
}

#[test]
fn string_views_valid_accepts_valid_views_and_rejects_bad_utf8_or_prefix() {
    let data_buf0 = b"prefix_zero_outline_value";
    let data_buf1 = b"xxxxsecond_buffer_long_text";
    let sizes: [i64; 2] = [data_buf0.len() as i64, data_buf1.len() as i64];

    // 4 rows:
    // 0: inline multi-byte UTF-8 ("h\u{00e9}llo", 6 bytes)
    // 1: outline into buf 0 at offset 0
    // 2: NULL slot with bogus bytes (must be skipped)
    // 3: outline into buf 1 at offset 4 ("second_buffer_long_text", 23 bytes)
    let mut views = AlignedViews([0u8; 16 * 4]);
    views.0[0..16].copy_from_slice(&make_inline_view("h\u{00e9}llo".as_bytes()));
    views.0[16..32].copy_from_slice(&make_outline_view(
        data_buf0.len() as u32,
        b"pref",
        0,
        0,
    ));
    views.0[32..48].copy_from_slice(&make_outline_view(64, b"BAD!", 77, 123_456));
    views.0[48..64].copy_from_slice(&make_outline_view(23, b"seco", 1, 4));

    let validity: [u8; 1] = [0b0000_1011];
    let mut buffers: [*const c_void; 5] = [
        validity.as_ptr().cast(),
        views.0.as_ptr().cast(),
        data_buf0.as_ptr().cast(),
        data_buf1.as_ptr().cast(),
        sizes.as_ptr().cast(),
    ];

    let col = import_utf8_view(4, 1, 0, &mut buffers).unwrap();
    assert_eq!(col.dtype(), DType::Utf8);
    assert_eq!(col.len(), 4);
    assert_eq!(col.str_at(0), Some("h\u{00e9}llo"));
    assert_eq!(col.str_at(1), Some("prefix_zero_outline_value"));
    assert!(!col.is_valid(2));
    assert_eq!(col.str_at(3), Some("second_buffer_long_text"));

    // Invalid UTF-8 in inline view must be rejected by string_views_valid.
    let mut bad_inline = AlignedViews([0u8; 16]);
    bad_inline.0.copy_from_slice(&make_inline_view(&[0xff, 0xfe, b'a']));
    let empty_sizes: [i64; 0] = [];
    let mut bad_inline_bufs: [*const c_void; 3] = [
        null(),
        bad_inline.0.as_ptr().cast(),
        empty_sizes.as_ptr().cast(),
    ];
    let err = import_utf8_view(1, 0, 0, &mut bad_inline_bufs).unwrap_err();
    assert!(
        matches!(err, VolasError::Value(ref msg) if msg.contains("Invalid UTF-8")),
        "expected Invalid UTF-8 error, got {err:?}"
    );

    // Mismatched embedded prefix in outline view must be rejected by string_views_valid.
    let mut bad_prefix = AlignedViews([0u8; 16]);
    bad_prefix.0.copy_from_slice(&make_outline_view(
        data_buf0.len() as u32,
        b"NOPE",
        0,
        0,
    ));
    let one_size: [i64; 1] = [data_buf0.len() as i64];
    let mut bad_prefix_bufs: [*const c_void; 4] = [
        null(),
        bad_prefix.0.as_ptr().cast(),
        data_buf0.as_ptr().cast(),
        one_size.as_ptr().cast(),
    ];
    let err = import_utf8_view(1, 0, 0, &mut bad_prefix_bufs).unwrap_err();
    assert!(
        matches!(err, VolasError::Value(ref msg) if msg.contains("Mismatch between embedded prefix")),
        "expected prefix mismatch error, got {err:?}"
    );
}
