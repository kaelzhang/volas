//! Analytical CPython heap pricing for boxed Python objects.
//!
//! Object sizes are read once from the running interpreter via `sys.getsizeof`
//! and type metadata ([`Sizes`]). Each object's block size is computed purely
//! analytically from public interpreter configuration (`sys.flags`,
//! `PYTHONMALLOC`) and platform allocator geometry ([`Pymalloc`] up to its
//! small-object threshold, [`system_block`] past it, widened by CPython's
//! 3-word debug hooks when debug mode is active). This never redirects `fd 2`,
//! never imports `ctypes`, never resolves private CPython symbols, never runs
//! `sys._debugmallocstats()`, never probes `malloc`/`malloc_good_size`, and
//! never refuses `tracemalloc`, `mimalloc`, or custom allocators.
//!
//! Small ints (`-5..=256`), booleans, the missing singleton, the empty string,
//! and single-character Latin-1 strings are shared singletons that allocate
//! nothing. Lists hold one pointer per item; dicts grow their tables by
//! doubling (see [`dict_peak`]).

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use pyo3::PyTypeInfo;
use volas_core::{Column, ColumnView, Index, IndexKind, StrBuffer, Validity};

use crate::scalar::PyTimestamp;

/// One pointer slot of a list or an object array.
pub(crate) const POINTER: u128 = std::mem::size_of::<usize>() as u128;

/// `Py_TPFLAGS_HAVE_GC`: instances carry the GC header before the object.
const HAVE_GC: u64 = 1 << 14;

/// Fraction of a byte object costs are counted in: an object's share of the
/// pool or region its block lives in is rarely a whole number of bytes.
const SHARE: u128 = 1 << 16;

/// Whole bytes of a cost counted in [`SHARE`]s, rounded up.
#[inline]
fn whole(shares: u128) -> u128 { shares.div_ceil(SHARE) }

/// Resident size of a separately allocated native export buffer.
pub(crate) fn native_buffer_bytes(request: u128) -> u128 {
    if request == 0 { return 0; }
    #[cfg(target_vendor = "apple")]
    { whole(system_block(request)) }
    #[cfg(not(target_vendor = "apple"))]
    { request }
}

/// Analytical 64-bit CPython pymalloc geometry (no `fd 2` capture).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pymalloc {
    /// Largest request pymalloc serves; larger ones go to the system allocator.
    threshold: u128,
    /// Size-class step: a request takes the next multiple of it.
    alignment: u128,
    /// Pool size in bytes, and header bytes at the start of each pool.
    pool: u128,
    pool_header: u128,
}

impl Pymalloc {
    /// Standard 64-bit CPython pymalloc geometry for the running interpreter.
    fn for_python(py: Python<'_>) -> Self {
        let pool = match py.import("sys").and_then(|sys| sys.getattr("version_info")).and_then(|v| {
                let major: u32 = v.getattr("major")?.extract()?;
                let minor: u32 = v.getattr("minor")?.extract()?;
                Ok((major, minor))
            }) { Ok((major, minor)) if (major, minor) >= (3, 12) => 16384, _ => 4096, };
        Self { threshold: 512, alignment: 16, pool, pool_header: 48 }
    }

    /// Share of its pool a block for `request` bytes takes, in [`SHARE`]s.
    #[inline]
    fn block(&self, request: u128) -> u128 {
        let class = request.max(1).div_ceil(self.alignment) * self.alignment;
        (self.pool * SHARE).div_ceil((self.pool - self.pool_header) / class)
    }
}

/// Active allocator model for boxed Python objects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Allocator { pymalloc: Option<Pymalloc>, hooks: u128 }

impl Allocator {
    /// Determine CPython's allocator model purely from public interpreter flags
    /// (`sys.flags.dev_mode`, `sys.flags.ignore_environment`) and `PYTHONMALLOC`.
    /// Unknown or wrapped allocators (e.g. `tracemalloc`, `mimalloc`, custom
    /// embedders) fall back gracefully to analytical pymalloc pricing.
    fn read(py: Python<'_>) -> Self {
        let (dev_mode, ignore_env) = py.import("sys").and_then(|sys| sys.getattr("flags")).map(|flags| {
                let dev: bool = flags.getattr("dev_mode").and_then(|v| v.extract()).unwrap_or(false);
                let ignore: bool = flags.getattr("ignore_environment").and_then(|v| v.extract()).unwrap_or(false);
                (dev, ignore)
            }).unwrap_or((false, false));
        let env_name = (!ignore_env).then(|| std::env::var("PYTHONMALLOC").ok()).flatten();
        Self::from_config(env_name.as_deref(), dev_mode, Pymalloc::for_python(py))
    }

    fn from_config(name: Option<&str>, dev_mode: bool, pymalloc: Pymalloc) -> Self {
        match name {
            Some("malloc") => Self { pymalloc: None, hooks: 0 },
            Some("malloc_debug") => Self { pymalloc: None, hooks: 3 * POINTER },
            Some("pymalloc_debug") | Some("debug") => Self { pymalloc: Some(pymalloc), hooks: 3 * POINTER },
            Some("pymalloc") => Self { pymalloc: Some(pymalloc), hooks: 0 },
            // Default, empty, wrapped (`tracemalloc`), or alternative (`mimalloc` /
            // custom) allocators are priced analytically without refusing the export.
            _ => Self { pymalloc: Some(pymalloc), hooks: if dev_mode { 3 * POINTER } else { 0 } },
        }
    }

    /// Memory, in [`SHARE`]s, an object of `request` bytes takes.
    #[inline]
    fn object(&self, request: u128) -> u128 {
        let request = request.saturating_add(self.hooks);
        match self.pymalloc {
            Some(pymalloc) if request <= pymalloc.threshold => pymalloc.block(request),
            _ => system_block(request),
        }
    }
}

/// System allocator block for `request` bytes, in [`SHARE`]s, computed purely
/// analytically from platform allocator geometry without calling `malloc` or
/// `malloc_good_size`.
#[cfg(target_vendor = "apple")]
fn system_block(request: u128) -> u128 { apple_heap_block(request) }

#[cfg(target_os = "linux")]
fn system_block(request: u128) -> u128 { linux_heap_block(request) }

#[cfg(not(any(target_vendor = "apple", target_os = "linux")))]
fn system_block(request: u128) -> u128 { windows_heap_block(request) }

#[cfg(any(test, target_vendor = "apple"))]
const APPLE_TINY_MAX: u128 = 1008;
#[cfg(any(test, target_vendor = "apple"))]
const APPLE_SMALL_MAX: u128 = if cfg!(target_arch = "aarch64") { 32 * 1024 } else { 15 * 1024 };
#[cfg(any(test, target_vendor = "apple"))]
const APPLE_PAGE_SIZE: u128 = if cfg!(target_arch = "aarch64") { 16 * 1024 } else { 4 * 1024 };

/// Analytical 64-bit Apple libmalloc block share across tiny (16 B quantum),
/// small (512 B quantum), and page-aligned large regimes.
#[cfg(any(test, target_vendor = "apple"))]
fn apple_heap_block(request: u128) -> u128 {
    let region_share = |region: u128, quanta: u128, quantum: u128, block: u128| {
        (region * SHARE).div_ceil(quanta * quantum / block)
    };
    if request <= APPLE_TINY_MAX {
        let block = request.max(1).div_ceil(16) * 16;
        region_share(1 << 20, 64520, 16, block)
    } else if request <= APPLE_SMALL_MAX {
        let block = request.div_ceil(512) * 512;
        region_share(8 << 20, 16316, 512, block)
    } else {
        let rounded = request.checked_next_multiple_of(APPLE_PAGE_SIZE).unwrap_or(u128::MAX);
        rounded.saturating_mul(SHARE)
    }
}

/// Analytical 64-bit glibc malloc chunk size (header + 16-byte alignment,
/// minimum 32 bytes), without calling `malloc`/`free`.
#[cfg(any(test, target_os = "linux"))]
fn linux_heap_block(request: u128) -> u128 {
    let chunk = request.saturating_add(POINTER).checked_next_multiple_of(16).unwrap_or(u128::MAX).max(32);
    chunk.saturating_mul(SHARE)
}

#[cfg(any(test, not(any(target_vendor = "apple", target_os = "linux"))))]
const WINDOWS_X86_ENTRY: u128 = 8;
#[cfg(any(test, not(any(target_vendor = "apple", target_os = "linux"))))]
const WINDOWS_X64_ENTRY: u128 = WINDOWS_X86_ENTRY * (8 / 4);
#[cfg(any(test, not(any(target_vendor = "apple", target_os = "linux"))))]
const WINDOWS_LFH_BOUND: u128 = 0x800 * WINDOWS_X64_ENTRY;

#[cfg(any(test, not(any(target_vendor = "apple", target_os = "linux"))))]
fn windows_heap_block(request: u128) -> u128 {
    let entry = request.saturating_add(WINDOWS_X64_ENTRY);
    let block = if entry <= WINDOWS_LFH_BOUND { WINDOWS_LFH_BOUND } else { request.saturating_add(4 * WINDOWS_X64_ENTRY).checked_next_multiple_of(4096).unwrap_or(u128::MAX) };
    block.saturating_mul(SHARE)
}

/// Object sizes of the running interpreter, read once via `sys.getsizeof` and
/// type metadata.
#[derive(Clone, Copy)]
struct Sizes {
    float: u128,
    int_base: u128,
    int_digit: u128,
    digit_bits: u32,
    ascii_header: u128,
    compact_header: u128,
    list_header: u128,
    tuple_pair: u128,
    gc_header: u128,
    timestamp: u128,
    dict_header: u128,
    dict_object: u128,
    dict_entry: u128,
    dict_unicode_entry: u128,
}

#[derive(Clone, Copy)]
pub(crate) struct Layout { alloc: Allocator, sizes: Sizes }

static LAYOUT: PyOnceLock<Layout> = PyOnceLock::new();

pub(crate) fn layout(py: Python<'_>) -> PyResult<Layout> {
    if let Some(cached) = LAYOUT.get(py) {
        return Ok(*cached);
    }
    let read = Layout { alloc: Allocator::read(py), sizes: Sizes::read(py)? };
    Ok(*LAYOUT.get_or_init(py, || read))
}

impl Sizes {
    fn read(py: Python<'_>) -> PyResult<Self> {
        let sys = py.import("sys")?;
        let getsizeof = sys.getattr("getsizeof")?;
        let size = |object: &Bound<'_, PyAny>| -> PyResult<u128> { getsizeof.call1((object,))?.extract() };
        let type_size = |ty: &Bound<'_, pyo3::types::PyType>, attr: &str| -> PyResult<u128> {
            ty.getattr(attr)?.extract()
        };
        let tuple = py.get_type::<PyTuple>();
        let pair = PyTuple::new(py, [py.None(), py.None()])?;
        let tuple_pair = size(pair.as_any())?;
        let gc_header = tuple_pair.saturating_sub(type_size(&tuple, "__basicsize__")?)
            .saturating_sub(2 * type_size(&tuple, "__itemsize__")?);
        let latin = py.import("builtins")?.getattr("chr")?.call1((0xE9,))?.mul(2)?;
        let int = py.get_type::<PyInt>();
        let dict = py.get_type::<PyDict>();
        let dict_object = type_size(&dict, "__basicsize__")? + gc_header;
        let table = |keys: usize, text: bool| -> PyResult<u128> {
            let d = PyDict::new(py);
            for i in 0..keys {
                if text { d.set_item(format!("k{i}"), py.None())?; } else { d.set_item(1000 + i, py.None())?; }
            }
            Ok(size(d.as_any())?.saturating_sub(dict_object))
        };
        let (small, large, unicode) = (table(5, false)?, table(6, false)?, table(5, true)?);
        let dict_entry = large.saturating_sub(small).saturating_sub(8) / 5;
        let dict_header = small.saturating_sub(8).saturating_sub(5 * dict_entry);
        let ts_ty = py.get_type::<PyTimestamp>();
        let ts_basic = type_size(&ts_ty, "__basicsize__")?;
        let ts_flags: u64 = ts_ty.getattr("__flags__")?.extract()?;
        let ts_gc = if ts_flags & HAVE_GC != 0 { gc_header } else { 0 };
        Ok(Self {
            float: size(PyFloat::new(py, 0.5).as_any())?,
            int_base: type_size(&int, "__basicsize__")?,
            int_digit: type_size(&int, "__itemsize__")?,
            digit_bits: sys.getattr("int_info")?.getattr("bits_per_digit")?.extract()?,
            ascii_header: size(PyString::new(py, "").as_any())?.saturating_sub(1),
            compact_header: size(&latin)?.saturating_sub(3),
            list_header: size(PyList::empty(py).as_any())?,
            tuple_pair,
            gc_header,
            timestamp: ts_basic + ts_gc,
            dict_header,
            dict_object,
            dict_entry,
            dict_unicode_entry: unicode.saturating_sub(8).saturating_sub(dict_header) / 5,
        })
    }
}

impl Layout {
    pub(crate) fn pickle_dict(&self, keys: &[&str]) -> u128 {
        whole(self.alloc.object(self.sizes.dict_object))
            + self.dict_peak(keys.len(), keys.iter().map(|key| self.pickle_text(key)).sum(), true)
    }

    pub(crate) fn pickle_tuple(&self, count: usize) -> u128 {
        if count == 0 { return 0; }
        let bytes = self.sizes.tuple_pair - 2 * POINTER + count as u128 * POINTER;
        whole(self.alloc.object(bytes))
    }

    pub(crate) fn pickle_list(&self, count: usize) -> u128 {
        let slots = if count == 0 { 0 } else { self.alloc.object(count as u128 * POINTER) };
        whole(self.alloc.object(self.sizes.list_header) + slots)
    }

    pub(crate) fn pickle_text(&self, value: &str) -> u128 {
        whole(self.str_object(value))
    }

    pub(crate) fn pickle_integer(&self, value: i128) -> u128 {
        if (-5..=256).contains(&value) { return 0; }
        let bits = 128 - value.unsigned_abs().leading_zeros();
        whole(self.int_of(bits.div_ceil(self.sizes.digit_bits)))
    }

    pub(crate) fn pickle_typed_object(&self, ty: &Bound<'_, pyo3::types::PyType>) -> PyResult<u128> {
        let base: u128 = ty.getattr("__basicsize__")?.extract()?;
        let flags: u64 = ty.getattr("__flags__")?.extract()?;
        let gc = if flags & HAVE_GC != 0 { self.sizes.gc_header } else { 0 };
        Ok(whole(self.alloc.object(base + gc)))
    }

    #[inline]
    fn int_of(&self, digits: u32) -> u128 {
        self.alloc.object(self.sizes.int_base + self.sizes.int_digit * u128::from(digits))
    }

    #[inline]
    fn int_object(&self, x: i64) -> u128 {
        if (-5..=256).contains(&x) { return 0; }
        let bits = 64 - x.unsigned_abs().leading_zeros();
        self.int_of(bits.div_ceil(self.sizes.digit_bits).max(1))
    }

    fn str_object(&self, s: &str) -> u128 {
        if s.is_ascii() {
            return if s.len() <= 1 { 0 } else { self.alloc.object(self.sizes.ascii_header + s.len() as u128 + 1) };
        }
        let (chars, widest) = s.chars().fold((0u128, 0u32), |(n, w), c| (n + 1, w.max(c as u32)));
        if chars == 1 && widest < 256 { return 0; }
        let unit = match widest { 0..=0xFF => 1, 0x100..=0xFFFF => 2, _ => 4, };
        self.alloc.object(self.sizes.compact_header + unit * (chars + 1))
    }

    pub(crate) fn text_list_bytes<'a>(&self, len: usize, values: impl Iterator<Item = &'a str>) -> u128 {
        let slots = if len == 0 { 0 } else { self.alloc.object(len as u128 * POINTER) };
        let payload = values.map(|value| self.str_object(value)).sum::<u128>();
        whole(self.alloc.object(self.sizes.list_header) + slots + payload)
    }

    /// Bytes (in [`SHARE`]s) of the int objects `first, first + step, ...` (`len` of them),
    /// counted by digit band without visiting each label.
    fn range_int_objects(&self, first: i64, step: i64, len: usize) -> u128 {
        let within = |lo: i128, hi: i128| -> u128 {
            let (first, step, len) = (i128::from(first), i128::from(step), len as i128);
            if len == 0 { return 0; }
            let last = first + step * (len - 1);
            let (low, high, from_low) = if step >= 0 { (first, last, true) } else { (last, first, false) };
            let (lo, hi) = (lo.max(low), hi.min(high));
            if lo > hi { return 0; }
            if step == 0 { return len as u128; }
            let s = step.abs();
            let origin = if from_low { first } else { last };
            let start = (lo - origin + s - 1).div_euclid(s);
            let end = (hi - origin).div_euclid(s);
            (end - start + 1).max(0) as u128
        };
        let mut total = 0u128;
        let (mut digits, mut counted) = (1u32, 0u128);
        while counted < len as u128 {
            let shift = (digits * self.sizes.digit_bits).min(64);
            let bound = (1i128 << shift) - 1;
            let below = within(-bound, bound);
            total = total.saturating_add((below - counted).saturating_mul(self.int_of(digits)));
            counted = below;
            digits += 1;
        }
        total.saturating_sub(within(-5, 256).saturating_mul(self.int_of(1)))
    }

    fn dict_peak(&self, n: usize, objects: u128, unicode: bool) -> u128 {
        if n == 0 { return 0; }
        let entry = if unicode { self.sizes.dict_unicode_entry } else { self.sizes.dict_entry };
        let usable = |log2: u32| (2u128 << log2) / 3;
        let table = |log2: u32| {
            let index = match log2 { 0..=7 => 1, 8..=15 => 2, 16..=31 => 4, _ => 8, };
            self.alloc.object(self.sizes.dict_header + (1u128 << log2) * index + entry * usable(log2))
        };
        let (mut log2, mut replaced) = (3u32, 0u128);
        while n as u128 > usable(log2) {
            replaced = replaced.saturating_add(table(log2));
            log2 = 128 - ((((usable(log2) * 3) | 8) - 1) | 7).leading_zeros();
        }
        objects.saturating_add(whole(table(log2).saturating_add(replaced)))
    }
}

/// `s` boxed in a compact str object sized for its widest character.
pub(crate) fn text_object<'py>(py: Python<'py>, s: &str) -> PyResult<Bound<'py, PyAny>> {
    let (chars, widest) = s.chars().fold((0usize, 0u32), |(n, w), c| (n + 1, w.max(c as u32)));
    if s.is_ascii() || (chars == 1 && widest < 256) { return Ok(PyString::new(py, s).into_any()); }
    // SAFETY: a fresh compact str of `chars` units no wider than `widest`; every
    // unit is written, in the width its kind gives, before the object is shared.
    unsafe {
        let ptr = pyo3::ffi::PyUnicode_New(chars as pyo3::ffi::Py_ssize_t, widest);
        let object = Bound::from_owned_ptr_or_err(py, ptr)?;
        let data = pyo3::ffi::PyUnicode_DATA(ptr);
        match pyo3::ffi::PyUnicode_KIND(ptr) {
            1 => s.chars().enumerate().for_each(|(i, c)| *data.cast::<u8>().add(i) = c as u8),
            2 => s.chars().enumerate().for_each(|(i, c)| *data.cast::<u16>().add(i) = c as u16),
            _ => s.chars().enumerate().for_each(|(i, c)| *data.cast::<u32>().add(i) = c as u32),
        }
        Ok(object)
    }
}

/// `n` two-item tuple objects (`(label, value)`), GC header included.
pub(crate) fn tuple_pairs(py: Python<'_>, n: usize) -> PyResult<u128> {
    let layout = layout(py)?;
    Ok(whole((n as u128).saturating_mul(layout.alloc.object(layout.sizes.tuple_pair),)))
}

/// The heap of boxing the present cells of a column. Missing cells share the NA singleton.
pub(crate) fn cell_objects(py: Python<'_>, col: &Column) -> PyResult<u128> {
    let layout = layout(py)?;
    Ok(whole(match col.view() {
        ColumnView::F64(..) | ColumnView::F32(..) => {
            (col.count() as u128).saturating_mul(layout.alloc.object(layout.sizes.float))
        }
        ColumnView::I64(v, valid) => (0..v.len()).filter(|&i| valid.is_valid(i)).map(|i| layout.int_object(v[i])).sum(),
        ColumnView::I32(v, valid) => (0..v.len()).filter(|&i| valid.is_valid(i))
            .map(|i| layout.int_object(i64::from(v[i]))).sum(),
        ColumnView::Bool(..) => 0,
        ColumnView::Str(v, valid) => str_objects(&layout, v, valid),
        ColumnView::Datetime(..) => {
            (col.count() as u128).saturating_mul(layout.alloc.object(layout.sizes.timestamp))
        }
    }))
}

fn str_objects(layout: &Layout, v: &StrBuffer, valid: &Validity) -> u128 {
    (0..v.len()).filter(|&i| valid.is_valid(i)).map(|i| layout.str_object(v.get(i))).sum()
}

/// The heap of boxing every label of `index`.
pub(crate) fn label_objects(py: Python<'_>, index: &Index) -> PyResult<u128> {
    let layout = layout(py)?;
    Ok(whole(match index.kind() {
        IndexKind::Datetime(v, _) => { (v.len() as u128).saturating_mul(layout.alloc.object(layout.sizes.timestamp)) }
        IndexKind::Int64(v) => v.iter().map(|&x| layout.int_object(x)).sum(),
        IndexKind::Range { start, .. } => layout.range_int_objects(*start, 1, index.len()),
        IndexKind::IntRange(labels) => {
            let (first, step, len) = labels.parts();
            layout.range_int_objects(first, step, len)
        }
        IndexKind::Str(v) => (0..v.len()).map(|i| layout.str_object(v.get(i))).sum(),
    }))
}

/// Peak bytes a dict of `n` entries takes beside `objects` bytes of boxed keys/values.
pub(crate) fn dict_peak(py: Python<'_>, n: usize, objects: u128, unicode: bool) -> PyResult<u128> {
    Ok(layout(py)?.dict_peak(n, objects, unicode))
}

/// The heap of boxing each of `names` as a str object ([`text_object`]).
pub(crate) fn name_objects(py: Python<'_>, names: &[String]) -> PyResult<u128> {
    let layout = layout(py)?;
    Ok(whole(names.iter().map(|name| layout.str_object(name)).sum()))
}

/// The heap of boxing the present cells of a string buffer as str objects.
pub(crate) fn text_objects(py: Python<'_>, v: &StrBuffer, valid: &Validity) -> PyResult<u128> {
    Ok(whole(str_objects(&layout(py)?, v, valid)))
}

/// Compact copy allocation and minimum UTF-8 extent for a `PyString`.
pub(crate) fn compact_str_storage(text: &Bound<'_, PyString>) -> PyResult<(u128, u128)> {
    use pyo3::types::string::PyStringData;
    let layout = layout(text.py())?;
    // SAFETY: The string is live and immutable throughout the read.
    let (units, width, ascii) = match unsafe { text.data() }? {
        PyStringData::Ucs1(units) => (units.len(), 1u128, units.iter().all(u8::is_ascii)),
        PyStringData::Ucs2(units) => (units.len(), 2, false),
        PyStringData::Ucs4(units) => (units.len(), 4, false),
    };
    let header = if ascii { layout.sizes.ascii_header } else { layout.sizes.compact_header };
    let raw = header + (units as u128 + 1) * width;
    Ok((whole(layout.alloc.object(raw)), units as u128))
}

/// Exact heap bytes for a held Python cell object.
pub(crate) fn exact_cell_bytes(cell: &Bound<'_, PyAny>) -> PyResult<u128> {
    use pyo3::ffi;
    let py = cell.py();
    let layout = layout(py)?;
    if cell.is_exact_instance_of::<PyFloat>() { return Ok(whole(layout.alloc.object(layout.sizes.float))); }
    if let Ok(text) = cell.cast_exact::<PyString>() { return Ok(whole(layout.alloc.object(str_sizeof(text)?))); }
    if let Ok(integer) = cell.cast_exact::<PyInt>() {
        return crate::convert::try_py_int_i64(integer).map(|value| {
                let bits = 64 - value.unsigned_abs().leading_zeros();
                whole(layout.int_of(bits.div_ceil(layout.sizes.digit_bits).max(1)))
            }).ok_or_else(crate::coerce::int64_overflow);
    }
    if cell.is_exact_instance_of::<PyBool>() { return Ok(0); }
    // SAFETY: `cell` is a live object, borrowed for the call; its type's basicsize,
    // itemsize, var-object length (when `tp_itemsize > 0`), and flags are read in
    // place, running no Python code.
    let (size, flags) = unsafe {
        let ty = ffi::Py_TYPE(cell.as_ptr());
        let basic = (*ty).tp_basicsize.max(0) as u128;
        let item = (*ty).tp_itemsize.max(0) as u128;
        let extra = if item > 0 {
            let count = ffi::Py_SIZE(cell.as_ptr()).unsigned_abs() as u128;
            count.saturating_mul(item)
        } else { 0 };
        (basic.saturating_add(extra), ffi::PyType_GetFlags(ty))
    };
    let collected = if flags & HAVE_GC != 0 { layout.sizes.gc_header } else { 0 };
    Ok(whole(layout.alloc.object(size.saturating_add(collected))))
}

fn str_sizeof(text: &Bound<'_, PyString>) -> PyResult<u128> {
    static SIZEOF: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let py = text.py();
    let sizeof = SIZEOF.get_or_try_init(py, || { PyString::type_object(py).getattr("__sizeof__").map(Bound::unbind) })?;
    // SAFETY: `sizeof` (`str.__sizeof__`) and `text` are live; the call returns a new
    // reference, or NULL with the error set.
    let bytes = unsafe {
        Bound::from_owned_ptr_or_err(py, pyo3::ffi::PyObject_CallOneArg(sizeof.as_ptr(), text.as_ptr()))
    }?;
    let size_bytes: usize = bytes.extract()?;
    Ok(size_bytes as u128)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PYMALLOC_312: Pymalloc = Pymalloc { threshold: 512, alignment: 16, pool: 16384, pool_header: 48 };

    const SIZES_312: Sizes = Sizes {
        float: 24,
        int_base: 24,
        int_digit: 4,
        digit_bits: 30,
        ascii_header: 40,
        compact_header: 56,
        list_header: 56,
        tuple_pair: 56,
        gc_header: 16,
        timestamp: 48,
        dict_header: 32,
        dict_object: 64,
        dict_entry: 24,
        dict_unicode_entry: 16,
    };

    const CPYTHON_312: Layout = Layout {
        alloc: Allocator { pymalloc: Some(PYMALLOC_312), hooks: 0 },
        sizes: SIZES_312,
    };

    /// A pool's share for each of the blocks of a class it holds.
    fn pooled(class: u128) -> u128 { (16384 * SHARE).div_ceil((16384 - 48) / class) }

    #[test]
    fn objects_take_their_allocators_blocks() {
        let l = CPYTHON_312;
        let (c32, c48, c64) = (pooled(32), pooled(48), pooled(64));
        // a pool holds 510 blocks of 32 bytes and 31 of 512 past its 48-byte header
        assert_eq!([c32, pooled(512)], [(16384 * SHARE).div_ceil(510), (16384 * SHARE).div_ceil(31)]);
        assert_eq!([l.int_object(256), l.int_object(257), l.int_object(-6), l.int_object(1 << 59)], [0, c32, c32, c32]);
        assert_eq!([l.int_object(1 << 60), l.int_object(i64::MIN), l.int_object(i64::MAX)], [c48, c48, c48]);
        // a label range is priced by digit band, as each label would be
        for (first, step, len) in [
            (-10i64, 1i64, 300usize),
            (300, -3, 200),
            ((1 << 60) - 5, 2, 9),
            (i64::MIN, 1 << 58, 40),
            (7, 0, 4),
            (0, 1, 0),
            ((1 << 30) - 3, 1, 6),
        ] {
            let each: u128 = (0..len as i64).map(|i| l.int_object(first.wrapping_add(step.wrapping_mul(i)))).sum();
            assert_eq!(l.range_int_objects(first, step, len), each, "{first} {step} {len}");
        }
        assert_eq!(
            [l.str_object(""), l.str_object("a"), l.str_object("ab"), l.str_object(&"x".repeat(23))],
            [0, 0, c48, c64]
        );
        assert_eq!([l.str_object("é"), l.str_object("éa"), l.str_object("中文"), l.str_object("😀")], [0, c64, c64, c64]);
        // a 3.11 string header carries `wstr`: 'ab' is 48 + 3 bytes, a 64-byte class
        let wide = Layout { sizes: Sizes { ascii_header: 48, compact_header: 72,..SIZES_312 },..CPYTHON_312 };
        assert_eq!([wide.str_object("ab"), wide.str_object("éa")], [c64, pooled(80)]);
        // past the threshold the system allocator serves the object
        let long = "x".repeat(1000);
        assert_eq!(l.str_object(&long), system_block(1041));
        let off = Layout { alloc: Allocator { pymalloc: None, hooks: 0, }, sizes: SIZES_312 };
        assert_eq!(off.str_object("ab"), system_block(43));
        // the debug hooks add 24 bytes to each request before it is served
        let hooked = Layout { alloc: Allocator { pymalloc: Some(PYMALLOC_312), hooks: 24, }, sizes: SIZES_312 };
        assert_eq!(
            [hooked.alloc.object(24), hooked.str_object("ab"), hooked.str_object(&"x".repeat(450))],
            [c48, pooled(80), system_block(515)]
        );
        let malloc_debug = Layout { alloc: Allocator { pymalloc: None, hooks: 24, }, sizes: SIZES_312 };
        assert_eq!(malloc_debug.str_object("ab"), system_block(67));
        // every replaced table is held beside the final one and every object
        assert_eq!(l.dict_peak(0, 0, false), 0);
        assert_eq!(l.dict_peak(5, 0, false), whole(pooled(160)));
        // tables of 32 + 8 + 16 * 5 = 120 and 32 + 16 + 16 * 10 = 208 bytes
        assert_eq!(l.dict_peak(6, 60, true), 60 + whole(pooled(128) + pooled(208)));
    }

    #[test]
    fn the_windows_heap_bounds_scaled_entries() {
        let block = |request: u128| windows_heap_block(request) / SHARE;
        for request in 1..=WINDOWS_LFH_BOUND - WINDOWS_X64_ENTRY {
            assert_eq!(block(request), WINDOWS_LFH_BOUND);
            assert!(block(request) >= request + WINDOWS_X64_ENTRY);
        }
        let limit = WINDOWS_LFH_BOUND - WINDOWS_X64_ENTRY;
        assert_eq!(block(limit + 1), WINDOWS_LFH_BOUND + 4096);
        assert_eq!(block(1 << 20), (1 << 20) + 4096);
        for request in (48_000u128..=300_000).step_by(7) {
            let b = block(request);
            assert!(b >= request + WINDOWS_X64_ENTRY && b * 10 <= (request + WINDOWS_X64_ENTRY) * 11);
        }
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    #[test]
    fn windows_heap_blocks_fit_independent_calibration() {
        use pyo3::{ffi::c_str, types::PyList};
        use std::ffi::CStr;
        use std::io::Write;

        crate::entry_budget::initialize();
        Python::attach(|py| {
            let source = CStr::from_bytes_with_nul(
                concat!(include_str!("../../../test/windows_heap_calibration.py"), "\0").as_bytes(),
            ).unwrap();
            let calibration = PyModule::from_code(
                py,
                source,
                c_str!("windows_heap_calibration.py"),
                c_str!("windows_heap_calibration"),
            ).unwrap();
            let fixture = include_str!("../../../test/fixtures/windows_export_heap.tsv");
            let rows = calibration.call_method1("load_heap_calibration", (fixture,)).unwrap();
            let rows = rows.cast::<PyList>().unwrap();
            if rows.is_empty() {
                // libtest has no runtime skip status. Write directly to stderr so
                // the missing measurements are visible even on a successful run.
                let reason = calibration.getattr("UNCALIBRATED").unwrap().extract::<String>().unwrap();
                writeln!(std::io::stderr().lock(), "{reason}").unwrap();
                return;
            }
            for row in rows.iter() {
                let number = |key| row.get_item(key).unwrap().extract::<u128>().unwrap();
                let (request, measured, expected) = (number("request"), number("measured"), number("expected"));
                let plan = whole(windows_heap_block(request));
                assert!(request <= measured && measured <= plan && plan <= expected, "{row}, plan={plan}");
                assert!(plan * 10 <= measured * 11, "{row}, plan={plan}");
            }
        });
    }

    #[test]
    fn the_system_allocator_prices_a_block_at_least_its_request() {
        for request in [513u128, 1041, 1541, 5041, 20041, 40000, 100_000, 9_000_000] {
            let block = system_block(request);
            assert!(block >= request * SHARE, "{request}: {block}");
            #[cfg(any(target_vendor = "apple", target_os = "linux"))]
            assert!(block <= (request + request / 2 + 64) * SHARE, "{request}: {block}");
            #[cfg(not(any(target_vendor = "apple", target_os = "linux")))]
            assert!(block <= (request + WINDOWS_LFH_BOUND) * SHARE, "{request}: {block}");
        }
    }

    #[test]
    fn unknown_and_wrapped_allocators_fall_back_without_refusing() {
        for name in [None, Some(""), Some("default"), Some("mimalloc"), Some("custom")] {
            let alloc = Allocator::from_config(name, false, PYMALLOC_312);
            assert_eq!(alloc.pymalloc, Some(PYMALLOC_312));
            assert_eq!(alloc.hooks, 0);
            let dev_alloc = Allocator::from_config(name, true, PYMALLOC_312);
            assert_eq!(dev_alloc.pymalloc, Some(PYMALLOC_312));
            assert_eq!(dev_alloc.hooks, 3 * POINTER);
        }
        assert_eq!(Allocator::from_config(Some("pymalloc"), true, PYMALLOC_312).hooks, 0);
        assert_eq!(Allocator::from_config(Some("pymalloc_debug"), false, PYMALLOC_312).hooks, 3 * POINTER);
        assert_eq!(Allocator::from_config(Some("debug"), false, PYMALLOC_312).hooks, 3 * POINTER);
        assert_eq!(Allocator::from_config(Some("malloc"), true, PYMALLOC_312), Allocator { pymalloc: None, hooks: 0 });
        assert_eq!(
            Allocator::from_config(Some("malloc_debug"), false, PYMALLOC_312),
            Allocator { pymalloc: None, hooks: 3 * POINTER }
        );
    }

    #[test]
    fn analytical_system_blocks_never_overflow_and_bound_requests() {
        for req in [
            0u128,
            1,
            16,
            512,
            1008,
            1009,
            1041,
            15_360,
            15_361,
            20_049,
            32_768,
            32_769,
            40_000,
            usize::MAX as u128,
        ] {
            assert!(whole(apple_heap_block(req)) >= req, "apple {req}");
            assert!(whole(linux_heap_block(req)) >= req, "linux {req}");
            assert!(whole(windows_heap_block(req)) >= req, "windows {req}");
        }
        assert_eq!(apple_heap_block(u128::MAX), u128::MAX);
        assert_eq!(linux_heap_block(u128::MAX), u128::MAX);
        assert_eq!(windows_heap_block(u128::MAX), u128::MAX);
        assert_eq!(whole(windows_heap_block(24)), WINDOWS_LFH_BOUND);
        assert_eq!(whole(windows_heap_block(40_000)) % 4096, 0);
    }

    #[test]
    fn range_and_string_pricing_matches_per_item() {
        let layout = Layout { alloc: Allocator::from_config(Some("pymalloc"), false, PYMALLOC_312), sizes: SIZES_312 };
        assert_eq!(layout.int_object(256), 0);
        assert_eq!(layout.int_object(-5), 0);
        assert!(whole(layout.int_object(257)) >= 32);
        assert!(whole(layout.int_object(i64::MAX)) >= 48);
        for (first, step, len) in [
            (-10i64, 1i64, 300usize),
            (300, -3, 200),
            ((1 << 60) - 5, 2, 9),
            (i64::MIN, 1 << 58, 40),
            (7, 0, 4),
            (0, 1, 0),
            ((1 << 30) - 3, 1, 6),
        ] {
            let each: u128 = (0..len as i64).map(|i| layout.int_object(first.wrapping_add(step.wrapping_mul(i)))).sum();
            assert_eq!(layout.range_int_objects(first, step, len), each, "{first} {step} {len}");
        }
        assert_eq!(layout.str_object(""), 0);
        assert_eq!(layout.str_object("a"), 0);
        assert_eq!(layout.str_object("é"), 0);
        assert!(whole(layout.str_object("ab")) >= 48);
        assert!(whole(layout.str_object("éa")) >= 64);
        assert_eq!(layout.dict_peak(0, 0, false), 0);
        assert!(layout.dict_peak(6, 60, true) > 60);
    }

    #[test]
    fn boxed_estimates_bound_real_python_object_footprints() {
        use pyo3::types::PyBytes;

        crate::entry_budget::initialize();
        Python::attach(|py| {
            let getsizeof = py.import("sys").unwrap().getattr("getsizeof").unwrap();
            let sizeof = |obj: &Bound<'_, PyAny>| -> u128 { getsizeof.call1((obj,)).unwrap().extract().unwrap() };
            let layout = layout(py).unwrap();

            // None
            let none = py.None();
            let none_ref = none.bind(py);
            assert!(exact_cell_bytes(none_ref).unwrap() >= sizeof(none_ref));

            // floats
            for value in [0.0f64, 0.5, -1e300, f64::INFINITY] {
                let obj = PyFloat::new(py, value);
                let real = sizeof(obj.as_any());
                assert!(exact_cell_bytes(obj.as_any()).unwrap() >= real);
                assert!(whole(layout.alloc.object(layout.sizes.float)) >= real);
            }

            // ints of several digit bands
            for value in [0i64, -5, 256, 257, -6, 1 << 30, 1 << 60, i64::MAX, i64::MIN] {
                let obj = value.into_pyobject(py).unwrap();
                let real = sizeof(obj.as_any());
                assert!(exact_cell_bytes(obj.as_any()).unwrap() >= real, "int exact_cell_bytes({value})");
                if !(-5..=256).contains(&value) {
                    assert!(whole(layout.int_object(value)) >= real, "int_object({value})");
                }
            }

            // strings across ASCII / Latin-1 / BMP / astral and small / medium / large sizes
            let long_ascii = "x".repeat(600);
            let huge_ascii = "x".repeat(20_000);
            let bmp = "中文".repeat(50);
            let astral = "😀".repeat(30);
            for sample in [
                "",
                "a",
                "ab",
                "x".repeat(40).as_str(),
                long_ascii.as_str(),
                huge_ascii.as_str(),
                "éa",
                bmp.as_str(),
                astral.as_str(),
            ] {
                let obj = PyString::new(py, sample);
                let real = sizeof(obj.as_any());
                assert!(exact_cell_bytes(obj.as_any()).unwrap() >= real, "str exact_cell_bytes(len={})", sample.len());
                let is_singleton = sample.is_empty()
                    || (sample.chars().count() == 1 && (sample.chars().next().unwrap() as u32) < 256);
                if !is_singleton {
                    assert!(whole(layout.str_object(sample)) >= real, "str_object(len={})", sample.len());
                }
            }

            // bytes of several sizes
            for len in [0usize, 1, 40, 600, 20_000] {
                let data = vec![b'z'; len];
                let obj = PyBytes::new(py, &data);
                let real = sizeof(obj.as_any());
                assert!(exact_cell_bytes(obj.as_any()).unwrap() >= real, "bytes exact_cell_bytes(len={len})");
            }
        });
    }
}
