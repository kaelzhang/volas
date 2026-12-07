//! The CPython heap an export of boxed Python objects takes, priced as the running
//! interpreter (64-bit) allocates it so the export is admitted before its first
//! object exists.
//!
//! Every object size is read once from the interpreter itself ([`Layout`]): what
//! `sys.getsizeof` reports for a float, a two-item tuple, the empty string and a
//! fresh compact non-ASCII string, the int type's basic and digit sizes, the GC
//! header and the dict table's header and entries. So a 3.11 string (whose header
//! still carries `wstr`) is priced as 3.11 lays it out. pymalloc rounds every
//! object up to a 16-byte size class: a float (24 bytes) takes 32, an int of one or
//! two 30-bit digits (28 / 32) takes 32 and one of three digits (36, from 2^60)
//! takes 48. A small int (-5..=256), a bool, the missing singleton, the empty
//! string and a one-character Latin-1 string are shared singletons that allocate
//! nothing. A list holds one pointer per item in an exactly sized array; a dict
//! grows its table by doubling (see [`dict_peak`]).

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyFloat, PyInt, PyString, PyTuple};
use volas_core::{Column, ColumnView, Index, IndexKind, StrBuffer, Validity};

use crate::*;

/// One pointer slot of a list or an object array.
pub(crate) const POINTER: u128 = std::mem::size_of::<usize>() as u128;
/// `Py_TPFLAGS_HAVE_GC`: instances carry the GC header before the object.
const HAVE_GC: u64 = 1 << 14;

/// The object sizes of the running interpreter, read once.
struct Layout {
    float: u128,
    /// An int object's size before its digits, and each digit's size and bits.
    int_base: u128,
    int_digit: u128,
    digit_bits: u32,
    /// The compact str headers: an ASCII string's, and a non-ASCII one's.
    ascii_header: u128,
    compact_header: u128,
    /// A two-item tuple object, GC header included.
    tuple_pair: u128,
    gc_header: u128,
    /// A dict keys table's header and its entry for any key / for str keys.
    dict_header: u128,
    dict_entry: u128,
    dict_unicode_entry: u128,
}

static LAYOUT: PyOnceLock<Layout> = PyOnceLock::new();

fn layout(py: Python<'_>) -> PyResult<&'static Layout> {
    if let Some(layout) = LAYOUT.get(py) {
        return Ok(layout);
    }
    let read = Layout::read(py)?;
    Ok(LAYOUT.get_or_init(py, || read))
}

impl Layout {
    fn read(py: Python<'_>) -> PyResult<Self> {
        let getsizeof = py.import("sys")?.getattr("getsizeof")?;
        let size = |object: &Bound<'_, PyAny>| -> PyResult<u128> { getsizeof.call1((object,))?.extract() };
        let type_size = |ty: &Bound<'_, pyo3::types::PyType>, attr: &str| -> PyResult<u128> { ty.getattr(attr)?.extract() };
        let tuple = py.get_type::<PyTuple>();
        let pair = PyTuple::new(py, [py.None(), py.None()])?;
        let tuple_pair = size(pair.as_any())?;
        let gc_header = tuple_pair - type_size(&tuple, "__basicsize__")? - 2 * type_size(&tuple, "__itemsize__")?;
        // A fresh two-character Latin-1 string (no cached UTF-8 copy): the compact
        // header, two 1-byte units and the terminator.
        let latin = py.import("builtins")?.getattr("chr")?.call1((0xE9,))?.mul(2)?;
        let int = py.get_type::<PyInt>();
        // A dict's keys table past its object (and GC header): of 5 int keys (8 slots),
        // of 6 (16 slots) and of 5 str keys, each `header + slots + usable * entry`.
        let dict = py.get_type::<PyDict>();
        let dict_object = type_size(&dict, "__basicsize__")? + gc_header;
        let table = |keys: usize, text: bool| -> PyResult<u128> {
            let d = PyDict::new(py);
            for i in 0..keys {
                if text {
                    d.set_item(format!("k{i}"), py.None())?;
                } else {
                    d.set_item(1000 + i, py.None())?;
                }
            }
            Ok(size(d.as_any())? - dict_object)
        };
        let (small, large, unicode) = (table(5, false)?, table(6, false)?, table(5, true)?);
        let dict_entry = (large - small - 8) / 5;
        let dict_header = small - 8 - 5 * dict_entry;
        Ok(Self {
            float: size(PyFloat::new(py, 0.5).as_any())?,
            int_base: type_size(&int, "__basicsize__")?,
            int_digit: type_size(&int, "__itemsize__")?,
            digit_bits: py.import("sys")?.getattr("int_info")?.getattr("bits_per_digit")?.extract()?,
            ascii_header: size(PyString::new(py, "").as_any())? - 1,
            compact_header: size(&latin)? - 3,
            tuple_pair,
            gc_header,
            dict_header,
            dict_entry,
            dict_unicode_entry: (unicode - 8 - dict_header) / 5,
        })
    }

    /// The heap of an int object of `digits` digits.
    fn int_of(&self, digits: u32) -> u128 {
        size_class(self.int_base + self.int_digit * u128::from(digits))
    }

    /// The heap of the int object for `x`.
    fn int_object(&self, x: i64) -> u128 {
        if (-5..=256).contains(&x) {
            return 0;
        }
        let bits = 64 - x.unsigned_abs().leading_zeros();
        self.int_of(bits.div_ceil(self.digit_bits).max(1))
    }

    /// The heap of the compact str object holding `s`: the ASCII header, else the
    /// compact one and one 1-, 2- or 4-byte unit per character; then the terminator.
    fn str_object(&self, s: &str) -> u128 {
        if s.is_ascii() {
            return if s.len() <= 1 { 0 } else { size_class(self.ascii_header + s.len() as u128 + 1) };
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
        size_class(self.compact_header + unit * (chars + 1))
    }

    /// The heap of the int objects `first, first + step, ...` (`len` of them),
    /// counted by digit band without visiting each label: cached small ints, then
    /// one-digit ints, two-digit ints, and so on.
    fn range_int_objects(&self, first: i64, step: i64, len: usize) -> u128 {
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
        let mut total = 0;
        let (mut digits, mut counted) = (1u32, 0u128);
        while counted < len as u128 {
            // every magnitude below 2^(digits * digit_bits) fits `digits` digits
            let shift = (digits * self.digit_bits).min(64);
            let bound = (1i128 << shift) - 1;
            let below = within(-bound, bound);
            total += (below - counted) * self.int_of(digits);
            counted = below;
            digits += 1;
        }
        total - within(-5, 256) * self.int_of(1)
    }
}

/// `bytes` rounded up to pymalloc's 16-byte size class.
fn size_class(bytes: u128) -> u128 {
    bytes.div_ceil(16) * 16
}

/// A two-item tuple object (`(label, value)`), GC header included.
pub(crate) fn tuple_pair(py: Python<'_>) -> PyResult<u128> {
    Ok(size_class(layout(py)?.tuple_pair))
}

/// The heap of one `volas.Timestamp` instance, read from its type.
fn timestamp_object(py: Python<'_>) -> PyResult<u128> {
    let ty = py.get_type::<PyTimestamp>();
    let basic = ty.getattr("__basicsize__")?.extract::<u128>()?;
    let gc = if ty.getattr("__flags__")?.extract::<u64>()? & HAVE_GC != 0 { layout(py)?.gc_header } else { 0 };
    Ok(size_class(basic + gc))
}

/// The heap of boxing every cell of `col` ([`scalar_to_py`]).
pub(crate) fn cell_objects(py: Python<'_>, col: &Column) -> PyResult<u128> {
    let layout = layout(py)?;
    let n = col.len() as u128;
    Ok(match col.view() {
        ColumnView::F64(_) | ColumnView::F32(_) => n * size_class(layout.float),
        ColumnView::I64(v, valid) => (0..v.len()).filter(|&i| valid.is_valid(i)).map(|i| layout.int_object(v[i])).sum(),
        ColumnView::I32(v, valid) => {
            (0..v.len()).filter(|&i| valid.is_valid(i)).map(|i| layout.int_object(i64::from(v[i]))).sum()
        }
        ColumnView::Bool(..) => 0,
        ColumnView::Str(v, valid) => str_objects(layout, v, valid),
        ColumnView::Datetime(v) => v.iter().filter(|&&ns| ns != i64::MIN).count() as u128 * timestamp_object(py)?,
    })
}

/// The heap of the present cells of a string buffer as str objects.
fn str_objects(layout: &Layout, v: &StrBuffer, valid: &Validity) -> u128 {
    (0..v.len()).filter(|&i| valid.is_valid(i)).map(|i| layout.str_object(v.get(i))).sum()
}

/// The heap of boxing every label of `index` ([`label_to_py`]).
pub(crate) fn label_objects(py: Python<'_>, index: &Index) -> PyResult<u128> {
    let layout = layout(py)?;
    Ok(match index.kind() {
        IndexKind::Datetime(v, _) => v.len() as u128 * timestamp_object(py)?,
        IndexKind::Int64(v) => v.iter().map(|&x| layout.int_object(x)).sum(),
        IndexKind::Range { start, .. } => layout.range_int_objects(*start, 1, index.len()),
        IndexKind::IntRange(labels) => {
            let (first, step, len) = labels.parts();
            layout.range_int_objects(first, step, len)
        }
        IndexKind::Str(v) => (0..v.len()).map(|i| layout.str_object(v.get(i))).sum(),
    })
}

/// The most bytes a dict of `n` entries takes to build beside `objects` bytes of
/// boxed keys and values. Its table starts at 8 slots, two thirds of them usable;
/// when full it moves to the smallest power of two of at least three times the
/// entries. CPython frees each replaced table, but the C allocator may keep the
/// freed blocks resident (macOS does), so every replaced table is held to the
/// end beside the final one and every object: never less than the last resize's
/// two tables, and at most one more table's worth (the sizes halve going back). A
/// table is the interpreter's header, a 1- to 8-byte index per slot and one entry
/// per usable slot, a narrower one when every key is a str (`unicode`).
pub(crate) fn dict_peak(py: Python<'_>, n: usize, objects: u128, unicode: bool) -> PyResult<u128> {
    Ok(layout(py)?.dict_peak(n, objects, unicode))
}

impl Layout {
    fn dict_peak(&self, n: usize, objects: u128, unicode: bool) -> u128 {
        if n == 0 {
            return 0;
        }
        let entry = if unicode { self.dict_unicode_entry } else { self.dict_entry };
        let usable = |log2: u32| (2u128 << log2) / 3;
        let table = |log2: u32| {
            let index = match log2 {
                0..=7 => 1,
                8..=15 => 2,
                16..=31 => 4,
                _ => 8,
            };
            self.dict_header + (1u128 << log2) * index + entry * usable(log2)
        };
        let (mut log2, mut replaced) = (3u32, 0u128);
        while n as u128 > usable(log2) {
            replaced += table(log2);
            log2 = 128 - ((((usable(log2) * 3) | 8) - 1) | 7).leading_zeros();
        }
        objects + table(log2) + replaced
    }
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
pub(crate) fn admit_str_objects(
    py: Python<'_>,
    v: &StrBuffer,
    valid: &Validity,
    slot_copies: u8,
    role: &str,
) -> PyResult<()> {
    let pointers = v.len() as u128 * POINTER * u128::from(slot_copies);
    admit_objects(v.len(), str_objects(layout(py)?, v, valid) + pointers, role)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 64-bit CPython 3.12 layout, to check the pricing arithmetic.
    const CPYTHON_312: Layout = Layout {
        float: 24,
        int_base: 24,
        int_digit: 4,
        digit_bits: 30,
        ascii_header: 40,
        compact_header: 56,
        tuple_pair: 56,
        gc_header: 16,
        dict_header: 32,
        dict_entry: 24,
        dict_unicode_entry: 16,
    };

    #[test]
    fn objects_take_their_cpython_size_class() {
        let l = CPYTHON_312;
        assert_eq!([l.int_object(256), l.int_object(257), l.int_object(-6), l.int_object(1 << 59)], [0, 32, 32, 32]);
        assert_eq!([l.int_object(1 << 60), l.int_object(i64::MIN), l.int_object(i64::MAX)], [48, 48, 48]);
        // a label range is priced by digit band, as each label would be
        for (first, step, len) in [(-10i64, 1i64, 300usize), (300, -3, 200), ((1 << 60) - 5, 2, 9), (i64::MIN, 1 << 58, 40), (7, 0, 4), (0, 1, 0), ((1 << 30) - 3, 1, 6)] {
            let each: u128 = (0..len as i64).map(|i| l.int_object(first.wrapping_add(step.wrapping_mul(i)))).sum();
            assert_eq!(l.range_int_objects(first, step, len), each, "{first} {step} {len}");
        }
        assert_eq!([l.str_object(""), l.str_object("a"), l.str_object("ab"), l.str_object(&"x".repeat(23))], [0, 0, 48, 64]);
        assert_eq!([l.str_object("é"), l.str_object("éa"), l.str_object("中文"), l.str_object("😀")], [0, 64, 64, 64]);
        // a 3.11 string header carries `wstr`: 'ab' is 48 + 3 bytes, a 64-byte class
        let wide = Layout { ascii_header: 48, compact_header: 72, ..CPYTHON_312 };
        assert_eq!([wide.str_object("ab"), wide.str_object("éa")], [64, 80]);
        // every replaced table is held beside the final one and every object
        assert_eq!(l.dict_peak(0, 0, false), 0);
        assert_eq!(l.dict_peak(5, 0, false), 32 + 8 + 24 * 5);
        assert_eq!(l.dict_peak(6, 60, true), 60 + (32 + 8 + 16 * 5) + (32 + 16 + 16 * 10));
        assert_eq!(l.dict_peak(11, 0, false), (32 + 8 + 24 * 5) + (32 + 16 + 24 * 10) + (32 + 32 + 24 * 21));
    }
}
