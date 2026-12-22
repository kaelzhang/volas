//! Fast-path UTF-8 planning, SWAR ASCII validation, and bulk copying for Arrow
//! `Utf8` / `LargeUtf8` columns.

use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, GenericStringArray, OffsetSizeTrait};
use arrow_schema::DataType;
use volas_core::budget::{
    alloc_pre_funded_vec, capacity_overflow, try_extend_exact_vec, try_grow_exact_vec,
    try_push_exact_vec, MemoryReservation,
};
use volas_core::{Result, StrBuffer, VolasError};

use super::carve_vec;
use crate::c_abi::{scan_string_offsets, validate_string_offsets, Imported};
use crate::rows::cell;

pub(super) struct OwnedUtf8 {
    // Field order is load-bearing (AR7 §5.2): Vecs drop strictly BEFORE reservations refund.
    offsets: Vec<i64>,
    data: Vec<u8>,
    off_res: MemoryReservation,
    data_res: MemoryReservation,
}

impl OwnedUtf8 {
    pub(super) fn alloc_pre_funded(
        rows: usize,
        text_bytes: usize,
        parent: &mut MemoryReservation,
    ) -> Result<Self> {
        let off_cap = rows
            .checked_add(1)
            .ok_or_else(|| capacity_overflow("string offsets"))?;
        let mut offsets = alloc_pre_funded_vec::<i64>(off_cap, "string offsets")?;
        offsets.push(0);
        let (offsets, off_res) = carve_vec(offsets, parent, "string offsets")?;
        let (data, data_res) = match alloc_pre_funded_vec::<u8>(text_bytes, "string bytes")
            .and_then(|d| carve_vec(d, parent, "string bytes"))
        {
            Ok(pair) => pair,
            Err(err) => {
                drop(offsets);
                drop(off_res);
                return Err(err);
            }
        };
        Ok(Self {
            offsets,
            data,
            off_res,
            data_res,
        })
    }

    #[inline]
    pub(super) fn push(&mut self, text: &str) -> Result<()> {
        if !text.is_empty() {
            let bytes = text.as_bytes();
            if bytes.len() <= self.data.capacity() - self.data.len() {
                self.data.extend_from_slice(bytes);
            } else {
                try_extend_exact_vec(&mut self.data, bytes, &mut self.data_res, "string bytes")?;
            }
        }
        let end = i64::try_from(self.data.len())
            .map_err(|_| capacity_overflow("string offsets"))?;
        if self.offsets.len() < self.offsets.capacity() {
            self.offsets.push(end);
        } else {
            try_push_exact_vec(&mut self.offsets, end, &mut self.off_res, "string offsets")?;
        }
        Ok(())
    }

    /// Bulk-append a validated dense UTF-8 chunk (`offsets` monotonic, `0 <= first <= last`,
    /// `slice.len() == last - first`, and every cell span valid UTF-8).
    fn append_dense_validated<O: OffsetSizeTrait>(
        &mut self,
        slice: &[u8],
        offsets: &[O],
    ) -> Result<()> {
        let Some((&first_off, src_offsets)) = offsets.split_first() else {
            return Ok(());
        };
        if src_offsets.is_empty() {
            return Ok(());
        }
        let first = first_off.as_usize();
        let base = self.data.len();
        let new_data_len = base
            .checked_add(slice.len())
            .ok_or_else(|| capacity_overflow("string bytes"))?;
        // Final offset fits in `i64`; monotonicity guarantees every intermediate offset fits.
        i64::try_from(new_data_len).map_err(|_| capacity_overflow("string offsets"))?;

        let new_off_len = self
            .offsets
            .len()
            .checked_add(src_offsets.len())
            .ok_or_else(|| capacity_overflow("string offsets"))?;
        if new_off_len > self.offsets.capacity() {
            let next_cap = new_off_len.max(self.offsets.capacity().saturating_mul(2));
            try_grow_exact_vec(
                &mut self.offsets,
                next_cap,
                &mut self.off_res,
                "string offsets",
            )?;
        }

        if !slice.is_empty() {
            if slice.len() <= self.data.capacity() - self.data.len() {
                self.data.extend_from_slice(slice);
            } else {
                try_extend_exact_vec(&mut self.data, slice, &mut self.data_res, "string bytes")?;
            }
        }

        // Write widened/rebased offsets directly into spare capacity so LLVM vectorizes
        // `i32 -> i64` widening (or emits `memcpy` for `i64` when `delta == 0`).
        let dst = &mut self.offsets.spare_capacity_mut()[..src_offsets.len()];
        // Both `base` and `first` lie in `0..=i64::MAX`, so `delta` cannot overflow `i64`,
        // and for every `o in first..=last`, `(o as i64) + delta` lies in `base..=new_data_len`.
        let delta = (base as i64) - (first as i64);
        if delta == 0 {
            for (slot, &o) in dst.iter_mut().zip(src_offsets) {
                slot.write(o.as_usize() as i64);
            }
        } else {
            for (slot, &o) in dst.iter_mut().zip(src_offsets) {
                slot.write((o.as_usize() as i64).wrapping_add(delta));
            }
        }
        // SAFETY: all `src_offsets.len()` elements of `dst` were initialized above,
        // and `new_off_len <= self.offsets.capacity()`.
        unsafe {
            self.offsets.set_len(new_off_len);
        }
        Ok(())
    }

    /// Append a nullable non-dictionary string chunk whose whole payload slice
    /// `[offsets[0]..offsets[len]]` is verified all-ASCII (no per-cell `from_utf8` needed).
    fn append_nullable_ascii<O: OffsetSizeTrait>(
        &mut self,
        a: &GenericStringArray<O>,
    ) -> Result<()> {
        let offsets = a.value_offsets();
        let data = a.value_data();
        let new_off_len = self
            .offsets
            .len()
            .checked_add(a.len())
            .ok_or_else(|| capacity_overflow("string offsets"))?;
        if new_off_len > self.offsets.capacity() {
            let next_cap = new_off_len.max(self.offsets.capacity().saturating_mul(2));
            try_grow_exact_vec(
                &mut self.offsets,
                next_cap,
                &mut self.off_res,
                "string offsets",
            )?;
        }
        let nulls = a.nulls();
        for (i, w) in offsets.windows(2).enumerate() {
            if nulls.is_none_or(|n| n.is_valid(i)) {
                let start = w[0].as_usize();
                let end = w[1].as_usize();
                if start < end {
                    let bytes = &data[start..end];
                    if bytes.len() <= self.data.capacity() - self.data.len() {
                        self.data.extend_from_slice(bytes);
                    } else {
                        try_extend_exact_vec(
                            &mut self.data,
                            bytes,
                            &mut self.data_res,
                            "string bytes",
                        )?;
                    }
                }
            }
            let end = i64::try_from(self.data.len())
                .map_err(|_| capacity_overflow("string offsets"))?;
            self.offsets.push(end);
        }
        Ok(())
    }

    pub(super) fn finish(self) -> Result<StrBuffer> {
        StrBuffer::try_from_vecs_with_reservations(
            self.offsets,
            self.off_res,
            self.data,
            self.data_res,
        )
    }
}

/// Zero-dependency 64-byte unrolled SWAR ASCII check.
///
/// Returns `true` iff every byte in `bytes` is `< 0x80`. An all-ASCII byte slice
/// is mathematically guaranteed to be valid UTF-8 with every byte offset sitting
/// on a valid UTF-8 character boundary.
#[inline]
pub(super) fn is_all_ascii(bytes: &[u8]) -> bool {
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
    let mut chunks64 = bytes.chunks_exact(64);
    for block in &mut chunks64 {
        let w0 = u64::from_ne_bytes(block[0..8].try_into().unwrap());
        let w1 = u64::from_ne_bytes(block[8..16].try_into().unwrap());
        let w2 = u64::from_ne_bytes(block[16..24].try_into().unwrap());
        let w3 = u64::from_ne_bytes(block[24..32].try_into().unwrap());
        let w4 = u64::from_ne_bytes(block[32..40].try_into().unwrap());
        let w5 = u64::from_ne_bytes(block[40..48].try_into().unwrap());
        let w6 = u64::from_ne_bytes(block[48..56].try_into().unwrap());
        let w7 = u64::from_ne_bytes(block[56..64].try_into().unwrap());
        let acc = (w0 | w1) | (w2 | w3) | (w4 | w5) | (w6 | w7);
        if (acc & HIGH_BITS) != 0 {
            return false;
        }
    }
    let mut chunks8 = chunks64.remainder().chunks_exact(8);
    let mut acc = 0u64;
    for word in &mut chunks8 {
        acc |= u64::from_ne_bytes(word.try_into().unwrap());
    }
    if (acc & HIGH_BITS) != 0 {
        return false;
    }
    let mut tail = 0u8;
    for &b in chunks8.remainder() {
        tail |= b;
    }
    (tail & 0x80) == 0
}

/// Count the text of present cells.
///
/// For dense non-dictionary `Utf8`/`LargeUtf8` arrays whose offsets were already
/// verified during C-ABI admission (`src.offsets_validated()`), the total byte
/// length is O(1): `(offsets[len] - offsets[0]) as usize`.
/// A dictionary may copy a leaf once per key, so the resulting total uses `u128`
/// even when all source buffers are small.
pub(super) fn string_bytes<O: OffsetSizeTrait>(src: &Imported) -> Result<u128> {
    let s = src
        .array()
        .ok_or_else(|| VolasError::Value("string offsets must be aligned".into()))?;
    let mut leaf = s;
    while matches!(leaf.data_type(), DataType::Dictionary(..)) {
        leaf = leaf.as_any_dictionary().values();
    }
    if leaf.is_empty() {
        return Ok(0);
    }
    let a = leaf.as_string::<O>();
    let offsets = a.value_offsets();
    let limit = a.value_data().len();
    if !matches!(s.data_type(), DataType::Dictionary(..)) {
        if src.offsets_validated() {
            if a.null_count() == 0 {
                return Ok((offsets[a.len()].as_usize() - offsets[0].as_usize()) as u128);
            }
            let nulls = a.nulls();
            let mut total = 0u128;
            for (i, w) in offsets.windows(2).enumerate() {
                if nulls.is_none_or(|n| n.is_valid(i)) {
                    total = total.saturating_add((w[1].as_usize() - w[0].as_usize()) as u128);
                }
            }
            return Ok(total);
        }
        if a.null_count() == 0 {
            validate_string_offsets(offsets, limit)?;
            return Ok((offsets[a.len()].as_usize() - offsets[0].as_usize()) as u128);
        }
        return scan_string_offsets(offsets, limit, |i| a.is_valid(i));
    }
    validate_string_offsets(offsets, limit)?;
    Ok((0..s.len())
        .filter_map(|i| cell(s, i))
        .filter(|(a, i)| a.is_valid(*i))
        .map(|(a, i)| {
            let offsets = a.as_string::<O>().value_offsets();
            (offsets[i + 1].as_usize() - offsets[i].as_usize()) as u128
        })
        .sum())
}

#[inline]
fn invalid_utf8_err(err: std::str::Utf8Error) -> VolasError {
    VolasError::Value(format!("invalid string buffer: invalid UTF-8: {err}"))
}

/// Offsets were checked during admission or planning. Validate every present
/// cell's UTF-8 and copy into `builder`.
#[inline(never)]
pub(super) fn strings<O: OffsetSizeTrait>(builder: &mut OwnedUtf8, src: &ArrayRef) -> Result<()> {
    if matches!(src.data_type(), DataType::Dictionary(..)) {
        return strings_dictionary::<O>(builder, src);
    }
    let a = src.as_string::<O>();
    if a.is_empty() {
        return Ok(());
    }
    if a.null_count() == 0 {
        strings_dense(builder, a)
    } else {
        strings_nullable(builder, a)
    }
}

fn strings_dense<O: OffsetSizeTrait>(
    builder: &mut OwnedUtf8,
    a: &GenericStringArray<O>,
) -> Result<()> {
    let offsets = a.value_offsets();
    let len = a.len();
    let first = offsets[0].as_usize();
    let last = offsets[len].as_usize();
    let slice = &a.value_data()[first..last];
    if !is_all_ascii(slice) {
        std::str::from_utf8(slice).map_err(invalid_utf8_err)?;
        // Every interior offset must land on a UTF-8 character boundary:
        // a UTF-8 continuation byte (`0x80..=0xBF`) satisfies `(b as i8) < -0x40`.
        for (idx, &o) in offsets[1..len].iter().enumerate() {
            let rel = o.as_usize() - first;
            if rel < slice.len() && (slice[rel] as i8) < -0x40 {
                let span = &a.value_data()[offsets[idx].as_usize()..o.as_usize()];
                std::str::from_utf8(span).map_err(invalid_utf8_err)?;
                return Err(VolasError::Value(
                    "invalid string buffer: invalid UTF-8: offset splits a UTF-8 codepoint".into(),
                ));
            }
        }
    }
    builder.append_dense_validated(slice, offsets)
}

fn strings_nullable<O: OffsetSizeTrait>(
    builder: &mut OwnedUtf8,
    a: &GenericStringArray<O>,
) -> Result<()> {
    let offsets = a.value_offsets();
    let data = a.value_data();
    let first = offsets[0].as_usize();
    let last = offsets[a.len()].as_usize();
    if is_all_ascii(&data[first..last]) {
        return builder.append_nullable_ascii(a);
    }
    // Fallback: validate only present slots so arbitrary non-UTF-8 bytes in null slots
    // (permitted by the Arrow spec) are ignored and materialized as empty spans.
    let nulls = a.nulls();
    for (i, w) in offsets.windows(2).enumerate() {
        if nulls.is_none_or(|n| n.is_valid(i)) {
            let bytes = &data[w[0].as_usize()..w[1].as_usize()];
            let text = std::str::from_utf8(bytes).map_err(invalid_utf8_err)?;
            builder.push(text)?;
        } else {
            builder.push("")?;
        }
    }
    Ok(())
}

fn strings_dictionary<O: OffsetSizeTrait>(builder: &mut OwnedUtf8, src: &ArrayRef) -> Result<()> {
    for i in 0..src.len() {
        let Some((a, idx)) = cell(src, i) else {
            builder.push("")?;
            continue;
        };
        if a.is_null(idx) {
            builder.push("")?;
            continue;
        }
        let a = a.as_string::<O>();
        let offsets = a.value_offsets();
        let bytes = &a.value_data()[offsets[idx].as_usize()..offsets[idx + 1].as_usize()];
        let text = std::str::from_utf8(bytes).map_err(invalid_utf8_err)?;
        builder.push(text)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::ffi::{to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
    use arrow_array::{Array, ArrayRef, LargeStringArray, StringArray};
    use arrow_buffer::{Buffer as ArrowBuf, NullBuffer, OffsetBuffer};
    use volas_core::budget::MemoryBudget;
    use volas_core::{Column, ColumnView, FloatNaNMode, Validity, VolasError};

    use super::is_all_ascii;
    use crate::c_abi::{scan_string_offsets, validate_string_offsets};
    use crate::{
        column_from_arrow, ArrowColumnImport, ArrowInput, BudgetImportOptions, ImportOptions,
    };

    fn import_via_c_abi(array: &dyn Array) -> volas_core::Result<Column> {
        let (mut fa, fs) = to_ffi(&array.to_data()).expect("export to FFI");
        // SAFETY: `fa` and `fs` are live aligned C-Data structs exported by arrow-rs.
        let input = unsafe {
            ArrowInput::from_c_capsules(
                (&mut fa as *mut FFI_ArrowArray).cast(),
                (&fs as *const FFI_ArrowSchema).cast(),
            )
        }?;
        input.into_column(ImportOptions::default())
    }

    #[test]
    fn swar_ascii_check_covers_every_length_and_byte_position() {
        assert!(is_all_ascii(b""));
        for len in [1, 7, 8, 9, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 135] {
            let mut buf = vec![0x7fu8; len];
            assert!(is_all_ascii(&buf), "all 0x7f of len {len} must be ASCII");
            for pos in 0..len {
                buf[pos] = 0x80;
                assert!(!is_all_ascii(&buf), "0x80 at pos {pos}/{len} must fail");
                buf[pos] = 0xff;
                assert!(!is_all_ascii(&buf), "0xff at pos {pos}/{len} must fail");
                buf[pos] = b'a';
            }
        }
    }

    #[test]
    fn dense_utf8_c_abi_fast_path_handles_ascii_unicode_empty_slices_and_multichunk() {
        // Dense ASCII > 64 bytes (exercises 64-byte SWAR + O(1) string_bytes + vectorized offsets).
        let vals: Vec<String> = (0..128).map(|i| format!("SYM_{i:05}")).collect();
        let refs: Vec<&str> = vals.iter().map(String::as_str).collect();
        let arr32 = StringArray::from(refs.clone());
        let arr64 = LargeStringArray::from(refs.clone());
        for arr in [&arr32 as &dyn Array, &arr64 as &dyn Array] {
            let col = import_via_c_abi(arr).unwrap();
            assert_eq!(col.len(), 128);
            for (i, expected) in refs.iter().enumerate() {
                assert_eq!(col.str_at(i), Some(*expected));
            }
        }

        // All empty strings.
        let empties = StringArray::from(vec!["", "", ""]);
        let col = import_via_c_abi(&empties).unwrap();
        assert_eq!(col.len(), 3);
        assert_eq!(col.str_at(0), Some(""));
        assert_eq!(col.str_at(2), Some(""));

        // Non-ASCII valid UTF-8 with interior and trailing empty strings.
        let uni = StringArray::from(vec!["α", "", "βγ", "😀", ""]);
        let col = import_via_c_abi(&uni).unwrap();
        assert_eq!(
            (0..5).map(|i| col.str_at(i)).collect::<Vec<_>>(),
            vec![Some("α"), Some(""), Some("βγ"), Some("😀"), Some("")]
        );

        // Multi-chunk import with a sliced second chunk (delta != 0).
        let budget = MemoryBudget::tracked();
        let opts = BudgetImportOptions {
            copy: true,
            nan_to_na: FloatNaNMode::Preserve,
        };
        let mut import = ArrowColumnImport::new_funded(opts, &budget);
        let c1 = StringArray::from(vec!["hello", "world"]);
        let c2_full = StringArray::from(vec!["skip", "bbb", "cccc", "tail"]);
        let c2 = c2_full.slice(1, 2);
        for arr in [&c1 as &dyn Array, &c2 as &dyn Array] {
            let (mut fa, fs) = to_ffi(&arr.to_data()).unwrap();
            let input = unsafe {
                ArrowInput::from_c_capsules_in(
                    (&mut fa as *mut FFI_ArrowArray).cast(),
                    (&fs as *const FFI_ArrowSchema).cast(),
                    &budget,
                )
            }
            .unwrap();
            import.push(input).unwrap();
        }
        let col = import.finish_funded(&budget).unwrap();
        assert_eq!(
            (0..4).map(|i| col.str_at(i)).collect::<Vec<_>>(),
            vec![Some("hello"), Some("world"), Some("bbb"), Some("cccc")]
        );
    }

    #[test]
    fn dense_utf8_rejects_offset_splitting_multibyte_codepoint() {
        // Whole buffer "é" ([0xC3, 0xA9]) is valid UTF-8, but offset 1 splits the codepoint.
        // SAFETY: intentionally constructed with a mid-codepoint offset to test rejection.
        let split32 = unsafe {
            StringArray::new_unchecked(
                OffsetBuffer::new(vec![0i32, 1, 2].into()),
                ArrowBuf::from("é".as_bytes().to_vec()),
                None,
            )
        };
        let err = column_from_arrow(&(Arc::new(split32) as ArrayRef)).unwrap_err();
        assert!(matches!(err, VolasError::Value(ref m) if m.contains("invalid UTF-8")), "{err:?}");

        // Sliced variant (`first > 0`) with 4-byte emoji split at byte 2.
        let mut bytes = b"xx".to_vec();
        bytes.extend_from_slice("😀".as_bytes());
        // SAFETY: intentionally constructed with a mid-codepoint offset to test rejection.
        let split64 = unsafe {
            LargeStringArray::new_unchecked(
                OffsetBuffer::new(vec![2i64, 4, 6].into()),
                ArrowBuf::from(bytes),
                None,
            )
        };
        let err = column_from_arrow(&(Arc::new(split64) as ArrayRef)).unwrap_err();
        assert!(matches!(err, VolasError::Value(ref m) if m.contains("invalid UTF-8")), "{err:?}");
    }

    #[test]
    fn nullable_utf8_preserves_dirty_null_tolerance_and_ascii_fast_path() {
        // All-ASCII with non-empty payload inside a null slot: null bytes must not be copied.
        // SAFETY: offsets are monotonic and valid; null slot carries unspecified ASCII bytes.
        let ascii_null_payload = unsafe {
            StringArray::new_unchecked(
                OffsetBuffer::new(vec![0i32, 7, 11].into()),
                ArrowBuf::from(b"garbagegood".to_vec()),
                Some(NullBuffer::from(vec![false, true])),
            )
        };
        let col = import_via_c_abi(&ascii_null_payload).unwrap();
        let ColumnView::Str(sb, val) = col.view() else {
            panic!("expected Str");
        };
        assert!(!val.is_valid(0) && val.is_valid(1));
        assert_eq!(sb.get(0), "");
        assert_eq!(sb.get(1), "good");
        assert_eq!(sb.buffers().1.len(), 4);

        // Non-UTF-8 bytes in null slot + valid non-ASCII UTF-8 in present slot.
        // SAFETY: offsets are monotonic; non-UTF-8 sits only in the null slot.
        let dirty_null = unsafe {
            StringArray::new_unchecked(
                OffsetBuffer::new(vec![0i32, 2, 4].into()),
                ArrowBuf::from(vec![0xffu8, 0xfe, 0xce, 0xb1]),
                Some(NullBuffer::from(vec![false, true])),
            )
        };
        let col = import_via_c_abi(&dirty_null).unwrap();
        assert_eq!(
            col,
            Column::str_with(
                vec!["".into(), "α".into()],
                Validity::from_valid_iter(2, [false, true]).unwrap(),
            )
            .unwrap()
        );

        // Invalid UTF-8 in a present slot must still be rejected.
        // SAFETY: intentionally invalid UTF-8 in present slot.
        let bad_present = unsafe {
            StringArray::new_unchecked(
                OffsetBuffer::new(vec![0i32, 1, 3].into()),
                ArrowBuf::from(vec![b'a', 0xff, 0xfe]),
                Some(NullBuffer::from(vec![false, true])),
            )
        };
        let err = import_via_c_abi(&bad_present).unwrap_err();
        assert!(matches!(err, VolasError::Value(ref m) if m.contains("invalid UTF-8")), "{err:?}");
    }

    #[test]
    fn validate_string_offsets_matches_scan_string_offsets_on_all_edge_cases() {
        let cases: &[(&[i32], usize)] = &[
            (&[], 0),
            (&[0], 0),
            (&[-1], 5),
            (&[6], 5),
            (&[0, 0, 5], 5),
            (&[2, 5, 5], 5),
            (&[0, 3, 1, 3], 3),
            (&[0, -1, 3], 3),
            (&[0, 9, 3], 5),
            (&[2, 1], 3),
            (&[0, 9], 3),
        ];
        for &(offsets, limit) in cases {
            let fast = validate_string_offsets(offsets, limit);
            let slow = scan_string_offsets(offsets, limit, |_| false).map(|_| ());
            assert_eq!(fast, slow, "mismatch for offsets={offsets:?}, limit={limit}");
        }
    }
}
