//! The CPython heap an export of boxed Python objects takes, priced as CPython
//! (3.12+, 64-bit) allocates it so the export is admitted before its first object
//! exists.
//!
//! pymalloc rounds every object of up to 512 bytes up to a 16-byte size class: a
//! float (24 bytes) takes 32, an int of one or two 30-bit digits (28 / 32) takes 32
//! and one of three digits (36, from 2^60) takes 48, a two-item tuple with its GC
//! header (56) takes 64. A small int (-5..=256), a bool, the missing singleton, the
//! empty string and a one-character Latin-1 string are shared singletons that
//! allocate nothing. A list holds one pointer per item in an exactly sized array; a
//! dict grows its table by doubling (see [`dict_peak`]).

use pyo3::prelude::*;
use volas_core::{Column, ColumnView, Index, IndexKind, StrBuffer, Validity};

use crate::*;

/// One pointer slot of a list or an object array.
pub(crate) const POINTER: u128 = std::mem::size_of::<usize>() as u128;
/// A two-item tuple object (`(label, value)`), GC header included.
pub(crate) const TUPLE_PAIR: u128 = 64;
const FLOAT_OBJECT: u128 = 32;
/// `Py_TPFLAGS_HAVE_GC`: instances carry a 16-byte GC header before the object.
const HAVE_GC: u64 = 1 << 14;
const GC_HEADER: u128 = 16;

/// `bytes` rounded up to pymalloc's 16-byte size class.
fn size_class(bytes: u128) -> u128 {
    bytes.div_ceil(16) * 16
}

/// The heap of the int object for `x`.
fn int_object(x: i64) -> u128 {
    match x {
        -5..=256 => 0,
        _ if x.unsigned_abs() < 1 << 60 => 32,
        _ => 48,
    }
}

/// The heap of the compact str object holding `s`: an ASCII string's 40-byte
/// header, else a 56-byte header and one 1-, 2- or 4-byte unit per character, then
/// the terminator.
fn str_object(s: &str) -> u128 {
    if s.is_ascii() {
        return if s.len() <= 1 { 0 } else { size_class(40 + s.len() as u128 + 1) };
    }
    let (chars, widest) = s.chars().fold((0u128, 0u32), |(n, w), c| (n + 1, w.max(c as u32)));
    if chars == 1 && widest < 256 {
        return 0;
    }
    let unit = match widest {
        0..=0xFF => 1,
        0x100..=0xFFFF => 2,
        _ => 4,
    };
    size_class(56 + unit * (chars + 1))
}

/// The heap of one `volas.Timestamp` instance, read from its type.
fn timestamp_object(py: Python<'_>) -> PyResult<u128> {
    let ty = py.get_type::<PyTimestamp>();
    let basic = ty.getattr("__basicsize__")?.extract::<u128>()?;
    let gc = if ty.getattr("__flags__")?.extract::<u64>()? & HAVE_GC != 0 { GC_HEADER } else { 0 };
    Ok(size_class(basic + gc))
}

/// The heap of boxing every cell of `col` ([`scalar_to_py`]).
pub(crate) fn cell_objects(py: Python<'_>, col: &Column) -> PyResult<u128> {
    let n = col.len() as u128;
    Ok(match col.view() {
        ColumnView::F64(_) | ColumnView::F32(_) => n * FLOAT_OBJECT,
        ColumnView::I64(v, valid) => (0..v.len()).filter(|&i| valid.is_valid(i)).map(|i| int_object(v[i])).sum(),
        ColumnView::I32(v, valid) => (0..v.len()).filter(|&i| valid.is_valid(i)).map(|i| int_object(i64::from(v[i]))).sum(),
        ColumnView::Bool(..) => 0,
        ColumnView::Str(v, valid) => str_objects(v, valid),
        ColumnView::Datetime(v) => v.iter().filter(|&&ns| ns != i64::MIN).count() as u128 * timestamp_object(py)?,
    })
}

/// The heap of the present cells of a string buffer as str objects.
pub(crate) fn str_objects(v: &StrBuffer, valid: &Validity) -> u128 {
    (0..v.len()).filter(|&i| valid.is_valid(i)).map(|i| str_object(v.get(i))).sum()
}

/// The heap of boxing every label of `index` ([`label_to_py`]).
pub(crate) fn label_objects(py: Python<'_>, index: &Index) -> PyResult<u128> {
    Ok(match index.kind() {
        IndexKind::Datetime(v, _) => v.len() as u128 * timestamp_object(py)?,
        IndexKind::Int64(v) => v.iter().map(|&x| int_object(x)).sum(),
        IndexKind::Range { start, .. } => range_int_objects(*start, 1, index.len()),
        IndexKind::IntRange(labels) => {
            let (first, step, len) = labels.parts();
            range_int_objects(first, step, len)
        }
        IndexKind::Str(v) => (0..v.len()).map(|i| str_object(v.get(i))).sum(),
    })
}

/// The heap of the int objects `first, first + step, ...` (`len` of them),
/// counted by value band without visiting each label: cached small ints, then
/// 32-byte ints below 2^60 in magnitude, then 48-byte ones.
fn range_int_objects(first: i64, step: i64, len: usize) -> u128 {
    // How many of the labels lie in `[lo, hi]`.
    let within = |lo: i128, hi: i128| -> u128 {
        let (first, step, len) = (i128::from(first), i128::from(step), len as i128);
        if len == 0 {
            return 0;
        }
        let last = first + step * (len - 1);
        let (low, high, from_low) = if step >= 0 { (first, last, true) } else { (last, first, false) };
        let (lo, hi) = (lo.max(low), hi.min(high));
        if lo > hi {
            return 0;
        }
        if step == 0 {
            return len as u128;
        }
        let s = step.abs();
        let origin = if from_low { first } else { last };
        let start = (lo - origin + s - 1).div_euclid(s);
        let end = (hi - origin).div_euclid(s);
        (end - start + 1).max(0) as u128
    };
    let big = 1i128 << 60;
    let below = within(-(big - 1), big - 1);
    let cached = within(-5, 256);
    (below - cached) * 32 + (len as u128 - below) * 48
}

/// The most bytes a dict of `n` entries takes to build beside `objects` bytes of
/// boxed keys and values. Its table starts at 8 slots, two thirds of them usable;
/// when full it moves to the smallest power of two of at least three times the
/// entries. CPython frees each replaced table, but the C allocator may keep the
/// freed blocks resident (macOS does), so every replaced table is held to the
/// end beside the final one and every object: never less than the last resize's
/// two tables, and at most one more table's worth (the sizes halve going back). A table is a
/// 32-byte header, a 1- to 8-byte index per slot and one entry per usable slot:
/// 16 bytes when every key is a str (`unicode`), else 24.
pub(crate) fn dict_peak(n: usize, objects: u128, unicode: bool) -> u128 {
    if n == 0 {
        return 0;
    }
    let entry: u128 = if unicode { 16 } else { 24 };
    let usable = |log2: u32| (2u128 << log2) / 3;
    let table = |log2: u32| {
        let index = match log2 {
            0..=7 => 1,
            8..=15 => 2,
            16..=31 => 4,
            _ => 8,
        };
        32 + (1u128 << log2) * index + entry * usable(log2)
    };
    let (mut log2, mut replaced) = (3u32, 0u128);
    while n as u128 > usable(log2) {
        replaced += table(log2);
        log2 = 128 - ((((usable(log2) * 3) | 8) - 1) | 7).leading_zeros();
    }
    objects + table(log2) + replaced
}

/// Admit `bytes` of Python objects and containers for `n` cells under `role`.
pub(crate) fn admit_objects(n: usize, bytes: u128, role: &str) -> PyResult<()> {
    volas_core::admit_bytes(n, bytes, role).map_err(pyerr)
}

/// Admit boxing every cell of `col` held by `slot_copies` pointer arrays at once
/// (a list, an object array), before any object is created.
pub(crate) fn admit_cell_objects(py: Python<'_>, col: &Column, slot_copies: u8, role: &str) -> PyResult<()> {
    let n = col.len();
    let pointers = n as u128 * POINTER * u128::from(slot_copies);
    admit_objects(n, cell_objects(py, col)? + pointers, role)
}

/// [`admit_cell_objects`] for the present cells of a string buffer.
pub(crate) fn admit_str_objects(v: &StrBuffer, valid: &Validity, slot_copies: u8, role: &str) -> PyResult<()> {
    let pointers = v.len() as u128 * POINTER * u128::from(slot_copies);
    admit_objects(v.len(), str_objects(v, valid) + pointers, role)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn objects_take_their_cpython_size_class() {
        assert_eq!([int_object(256), int_object(257), int_object(-6), int_object(1 << 59)], [0, 32, 32, 32]);
        assert_eq!([int_object(1 << 60), int_object(i64::MIN), int_object(i64::MAX)], [48, 48, 48]);
        // a label range is priced by value band, as each label would be
        for (first, step, len) in [(-10i64, 1i64, 300usize), (300, -3, 200), ((1 << 60) - 5, 2, 9), (i64::MIN, 1 << 58, 40), (7, 0, 4), (0, 1, 0)] {
            let each: u128 = (0..len as i64).map(|i| int_object(first.wrapping_add(step.wrapping_mul(i)))).sum();
            assert_eq!(range_int_objects(first, step, len), each, "{first} {step} {len}");
        }
        assert_eq!([str_object(""), str_object("a"), str_object("ab"), str_object(&"x".repeat(23))], [0, 0, 48, 64]);
        assert_eq!([str_object("é"), str_object("éa"), str_object("中文"), str_object("😀")], [0, 64, 64, 64]);
        // every replaced table is held beside the final one and every object
        assert_eq!(dict_peak(0, 0, false), 0);
        assert_eq!(dict_peak(5, 0, false), 32 + 8 + 24 * 5);
        assert_eq!(dict_peak(6, 60, true), 60 + (32 + 8 + 16 * 5) + (32 + 16 + 16 * 10));
        assert_eq!(dict_peak(11, 0, false), (32 + 8 + 24 * 5) + (32 + 16 + 24 * 10) + (32 + 32 + 24 * 21));
    }
}
