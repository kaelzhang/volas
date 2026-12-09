//! The CPython heap an export of boxed Python objects takes, priced as the running
//! interpreter (64-bit) allocates it so the export is admitted before its first
//! object exists.
//!
//! Every object size is read once from the interpreter itself ([`Sizes`]): what
//! `sys.getsizeof` reports for a float, a two-item tuple, the empty string and a
//! fresh compact non-ASCII string, the int type's basic and digit sizes, the GC
//! header and the dict table's header and entries. So a 3.11 string (whose header
//! still carries `wstr`) is priced as 3.11 lays it out. Each object then takes the
//! memory its allocator really spends on it ([`Allocator`], which the interpreter
//! names at every admission, since `tracemalloc.start()` can wrap it at any
//! time): pymalloc up to its small-object threshold, the system allocator past
//! it, each request first widened by the debug hooks' header and trailer when
//! they are installed (`-X dev`, `PYTHONMALLOC=debug`); an allocator this model
//! does not know (tracemalloc's hooks, mimalloc) refuses the export with
//! `RuntimeError`. A small int (-5..=256), a
//! bool, the missing singleton, the empty string and a one-character Latin-1
//! string are shared singletons that allocate nothing. A list holds one pointer per
//! item in an exactly sized array; a dict grows its table by doubling (see
//! [`dict_peak`]).

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyDict, PyFloat, PyInt, PyString, PyTuple};
use volas_core::{Column, ColumnView, Index, IndexKind, StrBuffer, Validity};

use crate::*;

/// One pointer slot of a list or an object array.
pub(crate) const POINTER: u128 = std::mem::size_of::<usize>() as u128;
/// `Py_TPFLAGS_HAVE_GC`: instances carry the GC header before the object.
const HAVE_GC: u64 = 1 << 14;
/// The fraction of a byte object costs are counted in: an object's share of the
/// pool or region its block lives in is rarely a whole number of bytes.
const SHARE: u128 = 1 << 16;

/// Whole bytes of a cost counted in [`SHARE`]s, rounded up.
fn whole(shares: u128) -> u128 {
    shares.div_ceil(SHARE)
}

/// The resident size of a separately allocated native export buffer.
pub(crate) fn native_buffer_bytes(request: u128) -> u128 {
    #[cfg(target_vendor = "apple")]
    {
        whole(system_block(request))
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        request
    }
}

/// pymalloc's geometry, as the interpreter's own allocator statistics report it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pymalloc {
    /// The largest request pymalloc serves; larger ones go to the system allocator.
    threshold: u128,
    /// The size-class step: a request takes the next multiple of it.
    alignment: u128,
    /// A pool, and the header at its start; a pool holds blocks of one class.
    pool: u128,
    pool_header: u128,
}

impl Pymalloc {
    /// Read from `sys._debugmallocstats()`, which writes to the C `stderr`: its
    /// threshold and class count, its pool size, and the bytes its pools' headers
    /// take. No pymalloc (`PYTHONMALLOC=malloc`) prints no tables: `None`. The
    /// report is captured by pointing descriptor 2 at a temporary file for the
    /// call; the geometry is fixed when the interpreter starts, so it is read
    /// once ([`pymalloc_geometry`]).
    fn read(py: Python<'_>) -> PyResult<Option<Self>> {
        let os = py.import("os")?;
        let sink = py.import("tempfile")?.call_method0("TemporaryFile")?;
        let saved = os.call_method1("dup", (2,))?;
        os.call_method1("dup2", (sink.call_method0("fileno")?, 2))?;
        let reported = py.import("sys")?.call_method0("_debugmallocstats");
        os.call_method1("dup2", (&saved, 2))?;
        os.call_method1("close", (saved,))?;
        reported?;
        sink.call_method1("seek", (0,))?;
        let data = sink.call_method0("read")?;
        let text = data.cast::<PyBytes>()?.as_bytes();
        sink.call_method0("close")?;
        Self::parse(&String::from_utf8_lossy(text))
            .map_err(|line| PyRuntimeError::new_err(format!("cannot read pymalloc's geometry from sys._debugmallocstats(): {line}")))
    }

    /// The geometry in a `_debugmallocstats` report; `Err` names what is missing.
    fn parse(report: &str) -> Result<Option<Self>, &'static str> {
        let number = |text: &str| text.trim().trim_end_matches('.').replace(',', "").parse::<u128>().ok();
        let mut lines = report.lines();
        let Some(head) = lines.find_map(|line| line.trim().strip_prefix("Small block threshold = ")) else {
            return Ok(None);
        };
        let (threshold, classes) = head.split_once(", in ").ok_or("the threshold line")?;
        let threshold = number(threshold).ok_or("the threshold")?;
        let classes = number(classes.trim_end_matches(" size classes.")).filter(|&c| c > 0).ok_or("the class count")?;
        let (mut pools, mut pool, mut headers) = (0u128, None, None);
        for line in lines {
            let fields: Vec<&str> = line.split_whitespace().collect();
            match fields.as_slice() {
                // a class row: class, size, pools, blocks in use, available blocks
                [class, _, used, _, _] if number(class).is_some() => pools += number(used).ok_or("a pool count")?,
                [_, "unused", "pools", "*", size, "bytes", ..] => pool = number(size),
                ["#", "bytes", "lost", "to", "pool", "headers", "=", lost] => headers = number(lost),
                _ => {}
            }
        }
        let (pool, headers) = (pool.ok_or("the pool size")?, headers.ok_or("the pool headers")?);
        let pool_header = headers.checked_div(pools).ok_or("a pool in use")?;
        Ok(Some(Self { threshold, alignment: threshold / classes, pool, pool_header }))
    }

    /// The share of its pool a block for `request` bytes takes: a pool holds as
    /// many blocks of the request's class as fit past its header.
    fn block(&self, request: u128) -> u128 {
        let class = request.max(1).div_ceil(self.alignment) * self.alignment;
        (self.pool * SHARE).div_ceil((self.pool - self.pool_header) / class)
    }
}

/// The allocator boxed objects come from: pymalloc up to its threshold, the
/// system allocator past it (or for every object when pymalloc is off). The
/// debug hooks wrap each request in `hooks` more bytes before either serves it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Allocator {
    pymalloc: Option<Pymalloc>,
    hooks: u128,
}

impl Allocator {
    /// The allocator the interpreter names as active now
    /// (`_PyMem_GetCurrentAllocatorName`): read at every admission, since
    /// `tracemalloc.start()` can wrap it at any time.
    fn read(py: Python<'_>) -> PyResult<Self> {
        Self::named(current_allocator(py)?.as_deref(), || pymalloc_geometry(py))
    }

    /// The allocator `name` names: pymalloc (whose geometry `pymalloc` reads) or
    /// the system allocator, each with or without the debug hooks, which add
    /// three `size_t` (the request's size and its leading and trailing guard
    /// bytes) to every request. Any other allocator (a custom one, mimalloc) is
    /// refused: its blocks are unknown.
    fn named(name: Option<&str>, pymalloc: impl FnOnce() -> PyResult<Option<Pymalloc>>) -> PyResult<Self> {
        let (pooled, hooked) = match name {
            Some("pymalloc") => (true, false),
            Some("pymalloc_debug") => (true, true),
            Some("malloc") => (false, false),
            Some("malloc_debug") => (false, true),
            other => {
                return Err(PyRuntimeError::new_err(format!(
                    "cannot price Python objects from the interpreter's {} allocator",
                    other.unwrap_or("custom")
                )))
            }
        };
        let pymalloc = if pooled {
            Some(pymalloc()?.ok_or_else(|| PyRuntimeError::new_err("pymalloc is active but sys._debugmallocstats() reports no pools"))?)
        } else {
            None
        };
        Ok(Self { pymalloc, hooks: if hooked { 3 * POINTER } else { 0 } })
    }

    /// The memory, in [`SHARE`]s, an object of `request` bytes really takes.
    fn object(&self, request: u128) -> u128 {
        let request = request + self.hooks;
        match self.pymalloc {
            Some(pymalloc) if request <= pymalloc.threshold => pymalloc.block(request),
            _ => system_block(request),
        }
    }
}

/// The address of CPython's `const char *_PyMem_GetCurrentAllocatorName(void)`,
/// looked up once through `ctypes.pythonapi` (every supported version exports it).
static ALLOCATOR_NAME: PyOnceLock<usize> = PyOnceLock::new();

/// The name of the allocator the interpreter runs now: `None` when hooks it does
/// not name (tracemalloc's, an embedder's) wrap it.
fn current_allocator(py: Python<'_>) -> PyResult<Option<String>> {
    let address = *ALLOCATOR_NAME
        .get_or_try_init(py, || -> PyResult<usize> {
            let ctypes = py.import("ctypes")?;
            let function = ctypes.getattr("pythonapi")?.getattr("_PyMem_GetCurrentAllocatorName")?;
            ctypes.call_method1("cast", (function, ctypes.getattr("c_void_p")?))?.getattr("value")?.extract()
        })
        .map_err(|error| PyRuntimeError::new_err(format!("cannot read the interpreter's allocator: {error}")))?;
    // SAFETY: `address` is CPython's `_PyMem_GetCurrentAllocatorName`, which takes
    // no argument and only reads the allocator hooks; this thread holds the GIL.
    let name = unsafe {
        let read: extern "C" fn() -> *const std::ffi::c_char = std::mem::transmute(address);
        let name = read();
        (!name.is_null()).then(|| std::ffi::CStr::from_ptr(name).to_string_lossy().into_owned())
    };
    Ok(name)
}

/// pymalloc's geometry, read once the first time pymalloc is named.
static PYMALLOC: PyOnceLock<Pymalloc> = PyOnceLock::new();

fn pymalloc_geometry(py: Python<'_>) -> PyResult<Option<Pymalloc>> {
    if let Some(geometry) = PYMALLOC.get(py) {
        return Ok(Some(*geometry));
    }
    Ok(Pymalloc::read(py)?.map(|geometry| *PYMALLOC.get_or_init(py, || geometry)))
}

/// The system allocator's block for `request` bytes, in [`SHARE`]s, as libmalloc
/// reports it: `malloc_good_size` gives the block, and the step to the next
/// block size its quantum. A 16-byte quantum lives in a 1 MiB tiny region and a
/// 512-byte one in an 8 MiB small region, whose metadata takes the rest of the
/// region beside 64520 and 16316 quanta (libmalloc's `NUM_TINY_BLOCKS` and
/// `NUM_SMALL_BLOCKS`); a block never straddles two regions, so each takes its
/// share of a region. A coarser quantum hands out whole pages, of which only the
/// pages the object writes become resident.
#[cfg(target_vendor = "apple")]
fn system_block(request: u128) -> u128 {
    let Ok(size) = usize::try_from(request) else { return request.saturating_mul(SHARE) };
    // SAFETY: `malloc_good_size` only computes a size; it allocates nothing.
    let (block, next) = unsafe {
        let block = libc::malloc_good_size(size);
        (block, libc::malloc_good_size(block + 1))
    };
    let region_share = |region: u128, quanta: u128, quantum: u128| {
        (region * SHARE).div_ceil(quanta * quantum / block as u128)
    };
    match next - block {
        16 => region_share(1 << 20, 64520, 16),
        512 => region_share(8 << 20, 16316, 512),
        _ => request.next_multiple_of(page_size()) * SHARE,
    }
}

/// The system allocator's block for `request` bytes, in [`SHARE`]s: the usable
/// size of a real allocation of that many bytes, and the size word before it
/// that the allocator keeps with every chunk.
#[cfg(target_os = "linux")]
fn system_block(request: u128) -> u128 {
    let Ok(size) = usize::try_from(request) else { return request.saturating_mul(SHARE) };
    // SAFETY: the block is freed right after its usable size is read.
    let usable = unsafe {
        let block = libc::malloc(size);
        if block.is_null() {
            return request.saturating_mul(SHARE);
        }
        let usable = libc::malloc_usable_size(block);
        libc::free(block);
        usable
    };
    (usable as u128 + POINTER) * SHARE
}

/// The system allocator's block for `request` bytes, in [`SHARE`]s, where it
/// reports none: the Windows heap ([`windows_heap_block`]).
#[cfg(not(any(target_vendor = "apple", target_os = "linux")))]
fn system_block(request: u128) -> u128 {
    windows_heap_block(request)
}

/// Valasek, *Understanding the Low Fragmentation Heap* (2010), Listing 10
/// gives the 32-bit eight-byte entry, including its four-byte pointer, and
/// the LFH description caps entries at 0x800 of those blocks. Scale both
/// entry words by the pointer-size ratio 8/4. The resulting bound is 32 KiB.
/// Charge that entire bound for any LFH request. The source gives no size
/// class sequence, so the estimate does not depend on bucket spacing.
#[cfg(any(test, not(any(target_vendor = "apple", target_os = "linux"))))]
const WINDOWS_X86_ENTRY: u128 = 8;
#[cfg(any(test, not(any(target_vendor = "apple", target_os = "linux"))))]
const WINDOWS_X64_ENTRY: u128 = WINDOWS_X86_ENTRY * (8 / 4);
#[cfg(any(test, not(any(target_vendor = "apple", target_os = "linux"))))]
const WINDOWS_LFH_BOUND: u128 = 0x800 * WINDOWS_X64_ENTRY;

/// The scaled LFH ceiling or a page-rounded backing block. Charge four
/// scaled entry words for large-block bookkeeping before page rounding.
/// Page rounding also bounds the lower granularity of variable-size blocks.
#[cfg(any(test, not(any(target_vendor = "apple", target_os = "linux"))))]
fn windows_heap_block(request: u128) -> u128 {
    let entry = request + WINDOWS_X64_ENTRY;
    let block = if entry <= WINDOWS_LFH_BOUND {
        WINDOWS_LFH_BOUND
    } else {
        (request + 4 * WINDOWS_X64_ENTRY).next_multiple_of(4096)
    };
    block * SHARE
}

/// The host's page size.
#[cfg(target_vendor = "apple")]
fn page_size() -> u128 {
    // SAFETY: `sysconf` reads a system configuration value.
    u128::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(4096).max(1)
}

/// The object sizes of the running interpreter, read once: they do not depend on
/// the allocator.
#[derive(Clone, Copy)]
struct Sizes {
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

static SIZES: PyOnceLock<Sizes> = PyOnceLock::new();

/// The heap an admission prices: the interpreter's object sizes and the
/// allocator it names now.
struct Layout {
    alloc: Allocator,
    sizes: Sizes,
}

fn layout(py: Python<'_>) -> PyResult<Layout> {
    let sizes = match SIZES.get(py) {
        Some(sizes) => *sizes,
        None => {
            let read = Sizes::read(py)?;
            *SIZES.get_or_init(py, || read)
        }
    };
    Ok(Layout { alloc: Allocator::read(py)?, sizes })
}

impl Sizes {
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
}

impl Layout {
    /// The memory, in [`SHARE`]s, of an int object of `digits` digits.
    fn int_of(&self, digits: u32) -> u128 {
        self.alloc.object(self.sizes.int_base + self.sizes.int_digit * u128::from(digits))
    }

    /// The memory, in [`SHARE`]s, of the int object for `x`.
    fn int_object(&self, x: i64) -> u128 {
        if (-5..=256).contains(&x) {
            return 0;
        }
        let bits = 64 - x.unsigned_abs().leading_zeros();
        self.int_of(bits.div_ceil(self.sizes.digit_bits).max(1))
    }

    /// The memory, in [`SHARE`]s, of the compact str object holding `s`: the ASCII
    /// header, else the compact one and one 1-, 2- or 4-byte unit per character;
    /// then the terminator.
    fn str_object(&self, s: &str) -> u128 {
        if s.is_ascii() {
            return if s.len() <= 1 { 0 } else { self.alloc.object(self.sizes.ascii_header + s.len() as u128 + 1) };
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
        self.alloc.object(self.sizes.compact_header + unit * (chars + 1))
    }

    /// The memory, in [`SHARE`]s, of the int objects `first, first + step, ...` (`len` of them),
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
            let shift = (digits * self.sizes.digit_bits).min(64);
            let bound = (1i128 << shift) - 1;
            let below = within(-bound, bound);
            total += (below - counted) * self.int_of(digits);
            counted = below;
            digits += 1;
        }
        total - within(-5, 256) * self.int_of(1)
    }
}

/// `s` boxed in a compact str object of exactly the size [`Layout::str_object`]
/// prices: an ASCII string, the empty string and a one-character Latin-1 one
/// (shared singletons) through the interpreter's own constructor, any other
/// written unit by unit into an object sized for its widest character (the
/// interpreter's UTF-8 decoder may leave a decoded string in a larger block).
pub(crate) fn text_object<'py>(py: Python<'py>, s: &str) -> PyResult<Bound<'py, PyAny>> {
    let (chars, widest) = s.chars().fold((0usize, 0u32), |(n, w), c| (n + 1, w.max(c as u32)));
    if s.is_ascii() || (chars == 1 && widest < 256) {
        return Ok(PyString::new(py, s).into_any());
    }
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
    Ok(whole(n as u128 * layout.alloc.object(layout.sizes.tuple_pair)))
}

/// The memory, in [`SHARE`]s, of one `volas.Timestamp` instance, read from its type.
fn timestamp_object(py: Python<'_>, layout: &Layout) -> PyResult<u128> {
    let ty = py.get_type::<PyTimestamp>();
    let basic = ty.getattr("__basicsize__")?.extract::<u128>()?;
    let gc = if ty.getattr("__flags__")?.extract::<u64>()? & HAVE_GC != 0 { layout.sizes.gc_header } else { 0 };
    Ok(layout.alloc.object(basic + gc))
}

/// The heap of boxing the present cells of a column. Missing cells share the NA singleton.
pub(crate) fn cell_objects(py: Python<'_>, col: &Column) -> PyResult<u128> {
    let layout = layout(py)?;
    Ok(whole(match col.view() {
        ColumnView::F64(..) | ColumnView::F32(..) => col.count() as u128 * layout.alloc.object(layout.sizes.float),
        ColumnView::I64(v, valid) => (0..v.len()).filter(|&i| valid.is_valid(i)).map(|i| layout.int_object(v[i])).sum(),
        ColumnView::I32(v, valid) => {
            (0..v.len()).filter(|&i| valid.is_valid(i)).map(|i| layout.int_object(i64::from(v[i]))).sum()
        }
        ColumnView::Bool(..) => 0,
        ColumnView::Str(v, valid) => str_objects(&layout, v, valid),
        ColumnView::Datetime(..) => col.count() as u128 * timestamp_object(py, &layout)?,
    }))
}

/// The memory, in [`SHARE`]s, of the present cells of a string buffer as str objects.
fn str_objects(layout: &Layout, v: &StrBuffer, valid: &Validity) -> u128 {
    (0..v.len()).filter(|&i| valid.is_valid(i)).map(|i| layout.str_object(v.get(i))).sum()
}

/// The heap of boxing every label of `index` ([`label_to_py`]).
pub(crate) fn label_objects(py: Python<'_>, index: &Index) -> PyResult<u128> {
    let layout = layout(py)?;
    Ok(whole(match index.kind() {
        IndexKind::Datetime(v, _) => v.len() as u128 * timestamp_object(py, &layout)?,
        IndexKind::Int64(v) => v.iter().map(|&x| layout.int_object(x)).sum(),
        IndexKind::Range { start, .. } => layout.range_int_objects(*start, 1, index.len()),
        IndexKind::IntRange(labels) => {
            let (first, step, len) = labels.parts();
            layout.range_int_objects(first, step, len)
        }
        IndexKind::Str(v) => (0..v.len()).map(|i| layout.str_object(v.get(i))).sum(),
    }))
}

/// The most bytes a dict of `n` entries takes to build beside `objects` bytes of
/// boxed keys and values. Its table starts at 8 slots, two thirds of them usable;
/// when full it moves to the smallest power of two of at least three times the
/// entries. CPython frees each replaced table, but the C allocator may keep the
/// freed blocks resident (macOS caches a freed large block, and returns a
/// medium one to the system only now and then), so every replaced table is held
/// to the end beside the final one and every object: never less than the last
/// resize's two tables, and at most one more table's worth (the sizes halve going
/// back). A table is the interpreter's header, a 1- to 8-byte index per slot and
/// one entry per usable slot, a narrower one when every key is a str
/// (`unicode`), in the block its allocator gives it.
pub(crate) fn dict_peak(py: Python<'_>, n: usize, objects: u128, unicode: bool) -> PyResult<u128> {
    Ok(layout(py)?.dict_peak(n, objects, unicode))
}

impl Layout {
    fn dict_peak(&self, n: usize, objects: u128, unicode: bool) -> u128 {
        if n == 0 {
            return 0;
        }
        let entry = if unicode { self.sizes.dict_unicode_entry } else { self.sizes.dict_entry };
        let usable = |log2: u32| (2u128 << log2) / 3;
        let table = |log2: u32| {
            let index = match log2 {
                0..=7 => 1,
                8..=15 => 2,
                16..=31 => 4,
                _ => 8,
            };
            self.alloc.object(self.sizes.dict_header + (1u128 << log2) * index + entry * usable(log2))
        };
        let (mut log2, mut replaced) = (3u32, 0u128);
        while n as u128 > usable(log2) {
            replaced += table(log2);
            log2 = 128 - ((((usable(log2) * 3) | 8) - 1) | 7).leading_zeros();
        }
        objects + whole(table(log2) + replaced)
    }
}

/// Admit `bytes` of Python objects and containers for `n` cells under `role`.
pub(crate) fn admit_objects(n: usize, bytes: u128, role: &str) -> PyResult<()> {
    volas_core::admit_bytes(n, bytes, role).map_err(pyerr)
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

#[cfg(test)]
mod tests {
    use super::*;

    /// pymalloc as 64-bit CPython 3.12 builds it.
    const PYMALLOC_312: Pymalloc = Pymalloc { threshold: 512, alignment: 16, pool: 16384, pool_header: 48 };

    /// The 64-bit CPython 3.12 object sizes, to check the pricing arithmetic.
    const SIZES_312: Sizes = Sizes {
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
    const CPYTHON_312: Layout = Layout { alloc: Allocator { pymalloc: Some(PYMALLOC_312), hooks: 0 }, sizes: SIZES_312 };

    /// A pool's share for each of the blocks of a class it holds.
    fn pooled(class: u128) -> u128 {
        (16384 * SHARE).div_ceil((16384 - 48) / class)
    }

    #[test]
    fn pymalloc_is_read_from_its_statistics() {
        let report = "Small block threshold = 512, in 32 size classes.\n\nclass   size   num pools   blocks in use  avail blocks\n\
            -----   ----   ---------   -------------  ------------\n    0     16           1              31           990\n\
            \x20  31    512           2              22            40\n\n# arenas allocated total           =                    2\n\
            46 unused pools * 16384 bytes      =              753,664\n# bytes lost to pool headers       =                  144\n";
        assert_eq!(Pymalloc::parse(report), Ok(Some(PYMALLOC_312)));
        // No tables: the interpreter allocates through the system allocator.
        assert_eq!(Pymalloc::parse(""), Ok(None));
        let truncated = "Small block threshold = 512, in 32 size classes.\n    0     16           1              31           990\n";
        assert_eq!(Pymalloc::parse(truncated), Err("the pool size"));
        assert_eq!(Pymalloc::parse("Small block threshold = 512\n"), Err("the threshold line"));
    }

    #[test]
    fn objects_take_their_allocators_blocks() {
        let l = CPYTHON_312;
        let (c32, c48, c64) = (pooled(32), pooled(48), pooled(64));
        // a pool holds 510 blocks of 32 bytes and 31 of 512 past its 48-byte header
        assert_eq!([c32, pooled(512)], [(16384 * SHARE).div_ceil(510), (16384 * SHARE).div_ceil(31)]);
        assert_eq!([l.int_object(256), l.int_object(257), l.int_object(-6), l.int_object(1 << 59)], [0, c32, c32, c32]);
        assert_eq!([l.int_object(1 << 60), l.int_object(i64::MIN), l.int_object(i64::MAX)], [c48, c48, c48]);
        // a label range is priced by digit band, as each label would be
        for (first, step, len) in [(-10i64, 1i64, 300usize), (300, -3, 200), ((1 << 60) - 5, 2, 9), (i64::MIN, 1 << 58, 40), (7, 0, 4), (0, 1, 0), ((1 << 30) - 3, 1, 6)] {
            let each: u128 = (0..len as i64).map(|i| l.int_object(first.wrapping_add(step.wrapping_mul(i)))).sum();
            assert_eq!(l.range_int_objects(first, step, len), each, "{first} {step} {len}");
        }
        assert_eq!([l.str_object(""), l.str_object("a"), l.str_object("ab"), l.str_object(&"x".repeat(23))], [0, 0, c48, c64]);
        assert_eq!([l.str_object("é"), l.str_object("éa"), l.str_object("中文"), l.str_object("😀")], [0, c64, c64, c64]);
        // a 3.11 string header carries `wstr`: 'ab' is 48 + 3 bytes, a 64-byte class
        let wide = Layout { sizes: Sizes { ascii_header: 48, compact_header: 72, ..SIZES_312 }, ..CPYTHON_312 };
        assert_eq!([wide.str_object("ab"), wide.str_object("éa")], [c64, pooled(80)]);
        // past the threshold the system allocator serves the object
        let long = "x".repeat(1000);
        assert_eq!(l.str_object(&long), system_block(1041));
        let off = Layout { alloc: Allocator { pymalloc: None, hooks: 0 }, sizes: SIZES_312 };
        assert_eq!(off.str_object("ab"), system_block(43));
        // the debug hooks add 24 bytes to each request before it is served
        let hooked = Layout { alloc: Allocator { pymalloc: Some(PYMALLOC_312), hooks: 24 }, sizes: SIZES_312 };
        assert_eq!([hooked.alloc.object(24), hooked.str_object("ab"), hooked.str_object(&"x".repeat(450))], [c48, pooled(80), system_block(515)]);
        let malloc_debug = Layout { alloc: Allocator { pymalloc: None, hooks: 24 }, sizes: SIZES_312 };
        assert_eq!(malloc_debug.str_object("ab"), system_block(67));
        // every replaced table is held beside the final one and every object
        assert_eq!(l.dict_peak(0, 0, false), 0);
        assert_eq!(l.dict_peak(5, 0, false), whole(pooled(160)));
        // tables of 32 + 8 + 16 * 5 = 120 and 32 + 16 + 16 * 10 = 208 bytes
        assert_eq!(l.dict_peak(6, 60, true), 60 + whole(pooled(128) + pooled(208)));
    }

    #[test]
    fn the_allocator_is_the_one_the_interpreter_names() {
        let geometry = || Ok(Some(PYMALLOC_312));
        let named = |name| Allocator::named(Some(name), geometry).unwrap();
        assert_eq!(named("pymalloc"), Allocator { pymalloc: Some(PYMALLOC_312), hooks: 0 });
        assert_eq!(named("pymalloc_debug"), Allocator { pymalloc: Some(PYMALLOC_312), hooks: 3 * POINTER });
        assert_eq!(named("malloc"), Allocator { pymalloc: None, hooks: 0 });
        assert_eq!(named("malloc_debug"), Allocator { pymalloc: None, hooks: 3 * POINTER });
        // an allocator the model does not know, and pymalloc without its pools, are refused
        Python::attach(|py| {
            for refused in [Allocator::named(Some("mimalloc"), geometry), Allocator::named(None, geometry), Allocator::named(Some("pymalloc"), || Ok(None))] {
                assert!(refused.unwrap_err().is_instance_of::<PyRuntimeError>(py));
            }
            // the running interpreter's own allocator is read
            assert_eq!(Allocator::read(py).map(|alloc| alloc.pymalloc.is_some()).ok(), Some(true));
        });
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

        Python::initialize();
        Python::attach(|py| {
            let source = CStr::from_bytes_with_nul(
                concat!(include_str!("../../../test/windows_heap_calibration.py"), "\0").as_bytes(),
            ).unwrap();
            let calibration = PyModule::from_code(
                py, source, c_str!("windows_heap_calibration.py"), c_str!("windows_heap_calibration"),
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
}
