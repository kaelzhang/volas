//! Coerce Python objects into volas columns / dtypes for construction.


use numpy::{Element, PyArray1, PyArray2, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray1, PyReadwriteArray2, PyUntypedArray, PyUntypedArrayMethods};

use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyList;
use volas_core::{
    datetime, Column, DType,
};

#[allow(unused_imports)]
use crate::*;
use crate::sequence::{admit_cells, declared_cells, listed, sequence_items, LIST_SLOT};

/// A NumPy element type every bit pattern of which is a value of the type — what Rust
/// may read out of a foreign buffer as it is. `bool` is not one (a byte other than 0 /
/// 1 is no Rust `bool`): bool arrays are read by byte value ([`numpy_bools`]).
pub(crate) trait Plain: Element + Copy {
    /// The NumPy kind character of the type (`f`, `i`, `u`).
    const KIND: u8;
    /// The value whose bytes are this one's in reverse order.
    fn swapped(self) -> Self;
}

macro_rules! plain {
    ($($t:ty => $kind:literal),* $(,)?) => {$(
        impl Plain for $t {
            const KIND: u8 = $kind;
            #[inline]
            fn swapped(self) -> Self {
                <$t>::from_bits(self.to_bits().swap_bytes())
            }
        }
    )*};
}

/// The integers read their bits as themselves.
trait Bits: Sized {
    fn to_bits(self) -> Self;
    fn from_bits(bits: Self) -> Self;
}

macro_rules! bits {
    ($($t:ty),*) => {$(
        impl Bits for $t {
            #[inline]
            fn to_bits(self) -> Self { self }
            #[inline]
            fn from_bits(bits: Self) -> Self { bits }
        }
    )*};
}

bits!(i64, i32, u64, u32, u16, u8);
plain!(f64 => b'f', f32 => b'f', i64 => b'i', i32 => b'i', u64 => b'u', u32 => b'u', u16 => b'u', u8 => b'u');

/// A 1-D NumPy array admitted into Rust as `T` values: the only way NumPy data reaches
/// a Rust slice in this crate ([`numpy_input`]). Its values are a contiguous, aligned
/// `[T]` — the array's own buffer when it already is one, read in place; otherwise a
/// copy Rust made itself, element by element at the array's byte strides and in its
/// byte order. No Python method of the array (a subclass may override `copy`, `astype`,
/// `view`, `__array__` …) takes part.
pub(crate) struct NumpyInput<'py, T: Plain>(Admitted<'py, T>);

enum Admitted<'py, T: Plain> {
    /// A contiguous, aligned array of native `T`, borrowed for reading.
    Borrowed(PyReadonlyArray1<'py, T>),
    /// Any other layout or byte order, read into Rust's own buffer.
    Owned(Vec<T>),
}

impl<T: Plain> NumpyInput<'_, T> {
    /// The values, in the array's logical order.
    pub(crate) fn values(&self) -> &[T] {
        match &self.0 {
            Admitted::Borrowed(array) if array.len() == 0 => &[], // no element: no pointer to vouch for
            // SAFETY: admission saw a contiguous array of `len` aligned native `T` at
            // `data` (`regular`), borrowed for reading for as long as `self` lives.
            Admitted::Borrowed(array) => unsafe { std::slice::from_raw_parts(array.data(), array.len()) },
            Admitted::Owned(values) => values,
        }
    }

    /// The values as an owned vector (Rust's own copy moves out; a borrow is copied).
    pub(crate) fn into_vec(self) -> PyResult<Vec<T>> {
        match self.0 {
            Admitted::Owned(values) => Ok(values),
            Admitted::Borrowed(_) => numpy_values(self.values().len(), |out| out.extend_from_slice(self.values())),
        }
    }
}

/// Whether Rust may see `len` elements at `data`, `stride` bytes apart, as a `[T]`:
/// an aligned start and one element per item size (any stride when there are fewer
/// than two elements). NumPy guarantees neither (a field of a packed record, a buffer
/// read at an odd offset), and a Rust reference to anything else is undefined behaviour.
fn regular<T>(data: *const T, len: usize, stride: isize) -> bool {
    (data as usize).is_multiple_of(std::mem::align_of::<T>()) && (len < 2 || stride == std::mem::size_of::<T>() as isize)
}

/// The `len` values `fill` reads out of a NumPy array, admitted against the host's memory
/// and reserved fallibly first (`MemoryError` naming the bytes, [`volas_core::reserve_rows`]):
/// an array's length is no proof of memory — a zero-stride array declares any length.
fn numpy_values<T>(len: usize, fill: impl FnOnce(&mut Vec<T>)) -> PyResult<Vec<T>> {
    let mut out = volas_core::reserve_rows(len, "NumPy values").map_err(pyerr)?;
    fill(&mut out);
    Ok(out)
}

/// `len` elements of `T` at `data`, `stride` bytes apart, read unaligned into Rust's
/// own buffer (byte-swapped when `swapped`), admitted first ([`numpy_values`]). Out of
/// line: the regular layout never comes here.
///
/// # Safety
/// The `len` elements must lie inside one live allocation, readable for the call.
#[cold]
#[inline(never)]
unsafe fn gathered<T: Plain>(data: *const u8, len: usize, stride: isize, swapped: bool) -> PyResult<Vec<T>> {
    numpy_values(len, |out| out.extend((0..len).map(|i| {
        // SAFETY: element `i` lies inside the allocation (the caller's contract);
        // every bit pattern is a `T` (`Plain`), read without assuming alignment.
        let value = unsafe { data.offset(i as isize * stride).cast::<T>().read_unaligned() };
        if swapped { value.swapped() } else { value }
    })))
}

/// A 1-D NumPy array of `T` values — native, or in the other byte order — admitted
/// into Rust ([`NumpyInput`]); `None` for any other value. The array's dtype, shape,
/// start and strides are read from the array object itself, never through Python.
pub(crate) fn numpy_input<'py, T: Plain>(v: &Bound<'py, PyAny>) -> PyResult<Option<NumpyInput<'py, T>>> {
    if let Ok(array) = v.cast::<PyArray1<T>>() {
        let reading = array.try_readonly()?;
        let (len, stride) = (array.len(), array.strides()[0]);
        if regular(array.data().cast_const(), len, stride) {
            return Ok(Some(NumpyInput(Admitted::Borrowed(reading))));
        }
        // SAFETY: NumPy's own description of a live array, borrowed for reading.
        let values = unsafe { gathered(array.data().cast::<u8>(), len, stride, false) }?;
        return Ok(Some(NumpyInput(Admitted::Owned(values))));
    }
    let Ok(array) = v.cast::<PyUntypedArray>() else { return Ok(None) };
    let dtype = array.dtype();
    let other_order = if cfg!(target_endian = "little") { b'>' } else { b'<' };
    let swapped = array.ndim() == 1
        && dtype.kind() == T::KIND
        && dtype.itemsize() == std::mem::size_of::<T>()
        && dtype.byteorder() == other_order;
    if !swapped {
        return Ok(None);
    }
    // SAFETY: the data pointer of a live NumPy array object; its own description says
    // `len` items of the size of `T` lie `stride` bytes apart from it, and nothing runs
    // Python (or writes the array) while they are read.
    let values = unsafe {
        gathered((*array.as_array_ptr()).fields.data.cast::<u8>(), array.len(), array.strides()[0], true)
    }?;
    Ok(Some(NumpyInput(Admitted::Owned(values))))
}

/// A 1-D NumPy bool array's values (`None` for any other value), read **by value**: a
/// byte is true when it is not zero, as NumPy reads it. NumPy does not keep a bool
/// array's bytes to 0 / 1 (`np.array([2], np.uint8).view(bool)`), and a Rust `bool`
/// holding any other byte is undefined behaviour — so the buffer is never seen as
/// `&[bool]`: it is read as the bytes it is, at the array's own byte stride.
pub(crate) fn numpy_bools(v: &Bound<'_, PyAny>) -> PyResult<Option<Vec<bool>>> {
    let Ok(array) = v.cast::<PyArray1<bool>>() else { return Ok(None) };
    let _reading = array.try_readonly()?;
    let (data, len, stride) = (array.data().cast::<u8>().cast_const(), array.len(), array.strides()[0]);
    if len == 0 {
        return Ok(Some(Vec::new())); // no element: no pointer to vouch for
    }
    if len == 1 || stride == 1 {
        // SAFETY: `len` initialized bytes at `data` (alignment 1), borrowed for reading
        // while `_reading` lives. A byte holds any bit pattern, a Rust `bool` does not.
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        return numpy_values(len, |out| out.extend(bytes.iter().map(|&b| b != 0))).map(Some);
    }
    // SAFETY: NumPy's own description of the live array, borrowed for reading.
    let bytes = unsafe { gathered::<u8>(data, len, stride, false) }?;
    // the gathered bytes become the bits in place: no second buffer
    Ok(Some(bytes.into_iter().map(|b| b != 0).collect()))
}

/// Whether two indices of a 2-D view reach one element — decided exactly, in constant
/// space (`fill_into` is a per-bar export). Crossing address spans are not shared
/// elements: `(3, 2)` stepping `(2, 3)` reaches 0, 3, 2, 5, 4, 7, each once.
///
/// The rule. Cells `(i, j)` and `(i', j')` meet iff `d·s = e·t` for `d = i − i'`,
/// `e = j' − j`, not both zero, with `|d| < rows`, `|e| < columns` and `s`, `t` the
/// row and column strides. `d` and `e` range over intervals symmetric about zero, so a
/// stride's sign changes nothing: take `a = |s|`, `b = |t|`. A view of no cell reaches
/// none; an axis of one cell has `d = 0` (or `e = 0`), so the other axis meets itself
/// iff it has more than one cell and a zero stride. With both axes longer than one cell, a zero
/// stride meets (`d = 1, e = 0`). Otherwise let `g = gcd(a, b)`: `d·(a/g) = e·(b/g)`
/// with `a/g`, `b/g` coprime forces `b/g | d` and `a/g | e`, so every solution is
/// `(d, e) = k·(b/g, a/g)`, and a non-zero one fits iff `b/g < rows` and `a/g < columns`.
/// The rule holds for strides in bytes as for strides in elements (a common factor
/// cancels in `b/g`, `a/g`).
fn aliased(shape: &[usize], strides: &[isize]) -> bool {
    let (rows, columns) = (shape[0], shape[1]);
    let (a, b) = (strides[0].unsigned_abs(), strides[1].unsigned_abs());
    if rows == 0 || columns == 0 {
        return false;
    }
    if rows == 1 || columns == 1 {
        return (rows > 1 && a == 0) || (columns > 1 && b == 0);
    }
    if a == 0 || b == 0 {
        return true;
    }
    let g = gcd(a, b);
    b / g < rows && a / g < columns
}

/// The greatest common divisor of two non-zero numbers (Euclid).
fn gcd(mut x: usize, mut y: usize) -> usize {
    while y != 0 {
        (x, y) = (y, x % y);
    }
    x
}

/// A 2-D NumPy array admitted as a destination Rust writes in place ([`numpy_output`]),
/// borrowed for writing while it lives. Its cells are seen as Rust views only when it
/// has at least one ([`NumpyOutput::cells`]).
pub(crate) struct NumpyOutput<'py, T: Element>(PyReadwriteArray2<'py, T>);

impl<'py, T: Element> NumpyOutput<'py, T> {
    /// The destination's shape, as NumPy describes it.
    pub(crate) fn shape(&self) -> &[usize] {
        self.0.shape()
    }

    /// The destination's cells, seen one column at a time; `None` when it has no cell.
    /// NumPy describes an array of no cell with a start and strides that vouch for
    /// nothing (`np.empty((3, 0))` steps `(0, 8)`, a reversed one points past its
    /// allocation), so no Rust view of one is ever formed — there is nothing to write.
    pub(crate) fn cells(&mut self) -> Option<NumpyCells<'_, T>> {
        let (shape, strides) = (self.0.shape(), self.0.strides());
        let (rows, columns) = (shape[0], shape[1]);
        if rows == 0 || columns == 0 {
            return None;
        }
        let (row_step, column_step) = (strides[0], strides[1]);
        let start = self.0.data().cast::<u8>();
        Some(NumpyCells { start, rows, columns, row_step, column_step, _out: std::marker::PhantomData })
    }
}

/// The cells of an admitted destination of at least one cell ([`NumpyOutput::cells`]),
/// mutably borrowed from it. A column is a 1-D Rust view: the destination as one 2-D
/// view would put an interleaved layout that holds each cell once (`(3, 2)` stepping
/// `(2, 3)` elements) through ndarray's span test, which refuses crossing spans.
pub(crate) struct NumpyCells<'a, T> {
    start: *mut u8,
    rows: usize,
    columns: usize,
    row_step: isize,
    column_step: isize,
    _out: std::marker::PhantomData<&'a mut T>,
}

impl<T> NumpyCells<'_, T> {
    /// Column `j`'s cells, top to bottom, as a Rust view borrowed from `self`.
    pub(crate) fn column_mut(&mut self, j: usize) -> ndarray::ArrayViewMut1<'_, T> {
        use ndarray::ShapeBuilder;
        assert!(j < self.columns, "column {j} of {}", self.columns);
        let step = self.row_step.unsigned_abs() / std::mem::size_of::<T>();
        // SAFETY: NumPy's own description of the live destination [`numpy_output`]
        // admitted — aligned, whole-element strides, no element reached through two
        // indices ([`aliased`]) — written only through this view while `self` (and the
        // array's writable borrow it extends) is held. Cell `(i, j)` lies `i · row_step +
        // j · column_step` bytes from `start`, so the column's lowest cell is row 0, or
        // its last row when the row stride is negative; a column of `rows ≥ 1` cells at
        // that start, stepping `|row_step|`, is exactly the column's cells.
        let mut column = unsafe {
            let top = self.start.offset(j as isize * self.column_step);
            let low = if self.row_step < 0 { top.offset(self.row_step * (self.rows as isize - 1)) } else { top };
            ndarray::ArrayViewMut1::from_shape_ptr(self.rows.strides(step), low.cast::<T>())
        };
        if self.row_step < 0 {
            column.invert_axis(ndarray::Axis(0));
        }
        column
    }
}

/// A 2-D NumPy array of exactly `T` as a destination Rust writes in place (`None` for any
/// other value). A read-only array, one whose start or strides Rust cannot see as `T`
/// values (unaligned, strides not whole elements), or one two of whose indices reach
/// one element ([`aliased`]) is refused: the caller asked for its own buffer to be
/// filled. Any other layout — C or Fortran order, negative or skipping strides — is
/// written in place.
pub(crate) fn numpy_output<'py, T: Element>(out: &Bound<'py, PyAny>, what: &str) -> PyResult<Option<NumpyOutput<'py, T>>> {
    let Ok(array) = out.cast::<PyArray2<T>>() else { return Ok(None) };
    let size = std::mem::size_of::<T>() as isize;
    let whole = array.strides().iter().all(|s| s % size == 0);
    if !(array.data() as usize).is_multiple_of(std::mem::align_of::<T>()) || !whole {
        return Err(PyValueError::new_err(format!(
            "{what} must be an aligned array whose strides are whole elements; pass a regular array"
        )));
    }
    let writing = array.try_readwrite().map_err(|_| PyValueError::new_err(format!("{what} must be writeable")))?;
    if aliased(array.shape(), array.strides()) {
        return Err(PyValueError::new_err(format!(
            "{what} reaches one element through two indices (a zero or overlapping stride); pass an array that holds every cell once"
        )));
    }
    Ok(Some(NumpyOutput(writing)))
}

/// Genuine NumPy time scalars, separate from any container with a time dtype.
pub(crate) fn is_numpy_time_scalar(obj: &Bound<'_, PyAny>, kind: &str) -> PyResult<bool> {
    let types = crate::convert::numpy_types(obj.py())?;
    let ty = if kind == "M" { &types.datetime64 } else { &types.timedelta64 };
    obj.is_instance(ty.bind(obj.py()))
}

pub(crate) fn numpy_time_dtype(dtype: &Bound<'_, PyAny>) -> PyResult<(String, i64)> {
    dtype.py().import("numpy")?.call_method1("datetime_data", (dtype,))?.extract()
}

/// Read a datetime array in its native unit. Pandas Series and DatetimeIndex
/// expose their UTC values as a datetime64 ndarray, including for a zoned dtype.
fn datetime_column(
    obj: &Bound<'_, PyAny>,
    array: Option<&Bound<'_, PyUntypedArray>>,
) -> PyResult<Option<Column>> {
    let values = match array {
        Some(array) if array.dtype().kind() == b'M' => array.clone(),
        Some(_) => return Ok(None),
        None => {
            if crate::array_like::dtype_kind(obj)? != Some(b'M') {
                return Ok(None);
            }
            if let Some(values) = obj.getattr_opt("values")?
                .and_then(|values| values.cast_into::<PyUntypedArray>().ok())
            {
                values
            } else {
                // A pandas DatetimeArray also implements NumPy's array protocol.
                // Its base dtype carries the native unit without the display zone.
                admit_cells(declared_cells(obj)?, 8, "NumPy values")?;
                let base = obj.getattr("dtype")?.getattr("base")?;
                obj.py().import("numpy")?.call_method1("asarray", (obj, base))?
                    .cast_into::<PyUntypedArray>()?
            }
        }
    };
    let (unit, count) = numpy_time_dtype(&values.dtype().into_any())?;
    let counts = numpy_time_counts(&values)?;
    let values = numpy_input::<i64>(&counts)?
        .ok_or_else(column_rank_error)?;
    let ns = datetime::datetime64_values_to_ns(values.values(), &unit, count).map_err(pyerr)?;
    Ok(Some(Column::datetime(ns)))
}

/// A datetime array's raw counts as a view — int64 in the array's own byte order, a
/// base-class `ndarray` of its shape (a subclass such as `np.matrix`, which keeps every
/// result 2-D, never decides what its counts look like). Nothing is expanded: counts
/// in the other byte order are read, swapped, by [`numpy_input`].
pub(crate) fn numpy_time_counts<'py>(array: &Bound<'py, PyUntypedArray>) -> PyResult<Bound<'py, PyAny>> {
    let py = array.py();
    let order = char::from(array.dtype().byteorder()).to_string();
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("dtype", numpy::dtype::<i64>(py).call_method1("newbyteorder", (order,))?)?;
    kwargs.set_item("type", py.get_type::<PyUntypedArray>())?;
    ndarray_method(array.as_any(), "view", &[], Some(&kwargs))
}

/// `array` viewed as a base-class `ndarray`: a subclass (e.g. `np.matrix`, which
/// keeps every result 2-D) never decides the shape of what is read from it.
pub(crate) fn base_ndarray<'py>(array: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    ndarray_method(array, "view", &[array.py().get_type::<PyUntypedArray>().into_any()], None)
}

/// A NumPy method called as NumPy's own (`numpy.ndarray.<name>(array, *args)`): what
/// the array is, never what a subclass's override of `name` makes of it.
pub(crate) fn ndarray_method<'py>(
    array: &Bound<'py, PyAny>,
    name: &str,
    args: &[Bound<'py, PyAny>],
    kwargs: Option<&Bound<'py, pyo3::types::PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = array.py();
    let call: Vec<Bound<'py, PyAny>> = std::iter::once(array.clone()).chain(args.iter().cloned()).collect();
    py.get_type::<PyUntypedArray>().getattr(name)?.call(pyo3::types::PyTuple::new(py, call)?, kwargs)
}

/// A NumPy datetime64 / timedelta64 SCALAR of `kind` as `(unit, count, raw)` —
/// its raw count in its native unit (`NaT` is `i64::MIN`); `None` for any other
/// object. The core unit owner then scales `raw` (checked).
pub(crate) fn numpy_time_value(
    obj: &Bound<'_, PyAny>,
    kind: &str,
) -> Option<PyResult<(String, i64, i64)>> {
    let read = || -> PyResult<Option<(String, i64, i64)>> {
        if !is_numpy_time_scalar(obj, kind)? {
            return Ok(None);
        }
        let (unit, count) = numpy_time_dtype(&obj.getattr("dtype")?)?;
        let raw = obj.call_method1("astype", ("int64",))?.call_method0("item")?.extract::<i64>()?;
        Ok(Some((unit, count, raw)))
    };
    read().transpose()
}

/// Parse a pandas-style dtype string to a volas [`DType`].
pub(crate) fn parse_dtype(s: &str) -> PyResult<DType> {
    Ok(match s {
        "float" | "float64" | "float_" | "double" | "f64" => DType::F64,
        "float32" | "single" | "f32" => DType::F32,
        "int" | "int64" | "int_" | "long" | "i64" => DType::I64,
        "int32" | "i32" => DType::I32,
        "bool" | "boolean" => DType::Bool,
        "str" | "string" => DType::Utf8,
        "datetime" | "datetime64" | "datetime64[ns]" => DType::Datetime,
        // volas has no object dtype. Reject pandas's catch-all spelling at the
        // boundary rather than silently aliasing it to str (which would stringify
        // numbers and reintroduce the object vocabulary into the API).
        "object" | "O" => {
            return Err(PyValueError::new_err(
                "volas has no object dtype; use \"str\" for text columns",
            ))
        }
        _ => return Err(PyValueError::new_err(format!("unknown dtype {s:?}"))),
    })
}

/// The epoch unit a `datetime64[...]` dtype string implies, or `None` when `s` is
/// not a datetime dtype. Bare `datetime` / `datetime64` / `datetime64[ns]` mean
/// nanoseconds; `datetime64[s|ms|us]` carry their own unit (pandas-aligned).
pub(crate) fn datetime_unit_of(s: &str) -> Option<&'static str> {
    match s {
        "datetime" | "datetime64" | "datetime64[ns]" => Some("ns"),
        "datetime64[s]" => Some("s"),
        "datetime64[ms]" => Some("ms"),
        "datetime64[us]" => Some("us"),
        _ => None,
    }
}

/// The NumPy mask API for a genuine MaskedArray, including `np.ma.masked`.
pub(crate) fn numpy_ma<'py>(v: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyModule>>> {
    if !v.is_instance_of::<PyUntypedArray>() || v.is_exact_instance_of::<PyUntypedArray>() {
        return Ok(None);
    }
    let ma = v.py().import("numpy.ma")?;
    Ok(v.is_instance(&ma.getattr("MaskedArray")?)?.then_some(ma))
}

/// Read a scalar's mask before Python can coerce its hidden value to a number.
pub(crate) fn is_masked_numpy_scalar(v: &Bound<'_, PyAny>) -> PyResult<bool> {
    let Ok(array) = v.cast::<PyUntypedArray>() else { return Ok(false) };
    if array.ndim() != 0 || v.is_exact_instance_of::<PyUntypedArray>() {
        return Ok(false);
    }
    match numpy_ma(v)? {
        Some(ma) => ma.call_method1("getmask", (v,))?.is_truthy(),
        None => Ok(false),
    }
}

/// A NumPy masked array (`numpy.ma.MaskedArray`): its mask marks missing cells,
/// so they become volas NA in the column built from the underlying data.
///
/// The mask is read first: a masked cell holds no value, so whatever its slot hides (an
/// integer past int64, an instant out of range, any object) is never converted — the
/// slot is converted holding the dtype's zero (`None` in an `object` array) instead.
///
/// NumPy expands both before the column is read — the mask (a flag a cell, made when the
/// array has none) and a copy of the data — so a cell's value and flag are admitted first.
pub(crate) fn masked_array_column(v: &Bound<'_, PyAny>) -> PyResult<Option<Column>> {
    let Some(ma) = numpy_ma(v)? else { return Ok(None) };
    let py = v.py();
    let array = v.cast::<PyUntypedArray>()?;
    admit_cells(Some(array.len()), array.dtype().itemsize() + 1, "NumPy values")?;
    let mask = ma.call_method1("getmaskarray", (v,))?;
    let missing = numpy_bools(&mask)?.ok_or_else(|| PyTypeError::new_err("a masked array's mask must be a 1-D bool array"))?;
    Column::check_missing_mask(array.len(), &missing).map_err(pyerr)?;
    // the data as a plain ndarray (what `.data` is, without a subclass's say in it)
    let mut data = base_ndarray(v)?;
    if missing.contains(&true) {
        data = ndarray_method(&data, "copy", &[], None)?;
        let dtype = data.cast::<PyUntypedArray>()?.dtype();
        let hole = match dtype.kind() {
            b'O' => py.None().into_bound(py),
            _ => py.import("numpy")?.call_method1("zeros", ((), dtype))?,
        };
        data.set_item(&mask, hole)?;
    }
    let col = pyany_to_column(&data)?;
    Ok(Some(col.with_missing_mask(&missing).map_err(pyerr)?))
}

/// The interop-private masked construction channel: a 3-tuple
/// `(values, missing_mask, dtype)` builds a TYPED column with a validity bitmap
/// in one step — `from_pandas`'s faithful inverse of `to_pandas`'s
/// `IntegerArray(values, mask)` export (a valueless or Int32 nullable
/// column keeps its declared dtype instead of decaying to float64/int64).
fn masked_typed_column(t: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<Option<Column>> {
    if t.len() != 3 {
        return Ok(None);
    }
    let Ok(dtype) = t.get_item(2)?.extract::<String>() else {
        return Ok(None);
    };
    let Some(mask) = applies(missing_flags(&t.get_item(1)?))? else {
        return Ok(None);
    };
    let dt = parse_dtype(&dtype)?;
    let vals = t.get_item(0)?;
    let array = column_array(&vals)?;
    let dense = match dt {
        DType::I64 => Column::i64(sequence_items(&vals, "int64 values")?),
        DType::I32 => Column::i32(sequence_items(&vals, "int32 values")?),
        DType::Bool => Column::bool(sequence_items(&vals, "bool values")?),
        DType::Utf8 => Column::str(sequence_items(&vals, "str values")?),
        DType::F64 => return masked_f64_column(&vals, &mask, array).map(Some),
        _ => {
            return Err(PyTypeError::new_err(
                "masked construction supports int64/int32/bool/str/float64",
            ))
        }
    };
    // mask = True means missing (pandas .isna()); a mask of another length raises
    Ok(Some(dense.with_missing_mask(&mask).map_err(pyerr)?))
}

/// Check exactness of the present cells before a declared float64 conversion. The values
/// are listed (a masked cell's own value is never read) only once their declared count is
/// admitted and matches the mask's.
fn masked_f64_column(vals: &Bound<'_, PyAny>, mask: &[bool], array: Option<&Bound<'_, PyUntypedArray>>) -> PyResult<Column> {
    let declared = declared_cells(vals)?;
    let masked = mask.contains(&true);
    if masked {
        admit_cells(declared, LIST_SLOT, if array.is_some() { "NumPy values" } else { "column values" })?;
    }
    if let Some(declared) = declared {
        Column::check_missing_mask(declared, mask).map_err(pyerr)?;
    }
    let normalized;
    let values = if masked {
        let py = vals.py();
        let cells = if array.is_some() {
            ndarray_method(vals, "tolist", &[], None)?
        } else {
            py.get_type::<PyList>().call1((vals,))?
        };
        let cells = cells.cast::<PyList>()?.iter().enumerate().map(|(i, cell)| {
            if mask.get(i) == Some(&true) { py.None().into_bound(py) } else { cell }
        });
        normalized = PyList::new(py, cells)?;
        normalized.as_any()
    } else {
        vals
    };
    pyany_to_column(values)?
        .with_missing_mask(mask).map_err(pyerr)?
        .convert_lossless(DType::F64).map_err(pyerr)
}

/// A converter's outcome for a value: `Some` what it converted to, `None` when the
/// converter does not apply to the value — pyo3 reports a value of another type as
/// `TypeError` and a number out of the target's range as `OverflowError` — and any
/// other error unchanged: one raised by the value's own code while it was converted
/// (`__float__`, `__index__`, `__iter__` …) is the caller's error, never a reason to
/// try the next converter.
pub(crate) fn applies<T>(converted: PyResult<T>) -> PyResult<Option<T>> {
    match converted {
        Ok(value) => Ok(Some(value)),
        Err(error) => Python::attach(|py| {
            let mismatch = error.is_instance_of::<PyTypeError>(py) || error.is_instance_of::<PyOverflowError>(py);
            if mismatch { Ok(None) } else { Err(error) }
        }),
    }
}

pub(crate) fn pyany_to_column(v: &Bound<'_, PyAny>) -> PyResult<Column> {
    if let Ok(t) = v.cast::<pyo3::types::PyTuple>() {
        if let Some(c) = masked_typed_column(t)? {
            return Ok(c);
        }
        // any other tuple is a sequence of values: the list rules (incl. the
        // exactness guards) apply unchanged
        return pyany_to_column(PyList::new(v.py(), t)?.as_any());
    }
    // A volas Series is an internal column, not a numpy boundary value: clone its
    // Column directly (preserving dtype + volas.NA). Without this it would fall
    // through to the array path below, invoking Series.__array__ and re-importing
    // the lossy float64 export (parity with `df['x'] = series`).
    if let Some(s) = borrowed::<PySeries>(v)? {
        return Ok(s.inner.data().clone());
    }
    let array = column_array(v)?;
    let plain_array = v.is_exact_instance_of::<PyUntypedArray>();
    if plain_array {
        // A plain ndarray cannot override dtype or supply a mask property.
        // Its native numeric types need only the shared input-layout admission.
        if let Some(col) = native_numeric_column(v)? {
            return Ok(col);
        }
    } else if let Some(col) = masked_array_column(v)? {
        return Ok(col);
    }
    if let Some(bits) = numpy_bools(v)? {
        return Ok(Column::bool(bits));
    }
    if let Some(col) = datetime_column(v, array)? {
        return Ok(col);
    }
    if let Some(col) = exact_array_kind(v)? {
        return Ok(col);
    }
    if !plain_array {
        if let Some(col) = native_numeric_column(v)? {
            return Ok(col);
        }
    }
    // A bytes object is one binary value, not a sequence of integer cells (iterating
    // it yields its byte values): volas has no binary dtype.
    if v.is_instance_of::<pyo3::types::PyBytes>() || v.is_instance_of::<pyo3::types::PyByteArray>() {
        return Err(PyTypeError::new_err(
            "bytes have no volas dtype; decode them to str, or pass a list of integers",
        ));
    }
    // Any other sequence of cells (a `deque`, a `range`, a pandas object, a class with
    // `__getitem__` / `__len__` registered as no `collections.abc.Sequence` …) is read
    // once into a list: every cell rule below — masked scalars, `Decimal`, integers
    // past int64, mixed int / float, `volas.NA` — is the list's, whichever sequence
    // carried the cells, and only a list reaches them. A string is one value, not a
    // sequence of characters.
    // A `range` is read as its integers directly, never listed.
    if !v.is_instance_of::<PyList>() && !v.is_instance_of::<pyo3::types::PyString>() && is_sequence(v) {
        if v.is_instance_of::<pyo3::types::PyRange>() {
            if let Some(values) = applies(sequence_items::<i64>(v, "int64 values"))? {
                return Ok(if values.is_empty() { Column::f64(Vec::new()) } else { Column::i64(values) });
            }
        }
        if let Some(list) = applies(listed(v))? {
            return pyany_to_column(&list);
        }
    }
    if let Ok(list) = v.cast::<PyList>() {
        if let Some(normalized) = normalize_list_scalars(list)? {
            return pyany_to_column(normalized.as_any());
        }
    }
    // A Python list infers its dtype like pandas/NumPy: all-bool -> bool, all-int
    // -> int64, else float64 (empty -> float64). Bool / int are tried before float
    // because a strict bool/int extraction won't match a float list.
    if let Some(vv) = applies(sequence_items::<bool>(v, "bool values"))? {
        if !vv.is_empty() {
            return Ok(Column::bool(vv));
        }
    }
    if let Some(vv) = applies(sequence_items::<i64>(v, "int64 values"))? {
        if !vv.is_empty() {
            return Ok(Column::i64(vv));
        }
    }
    // Values with NO exact volas representation must error, never silently
    // demote to lossy float64:
    //  - a python int beyond i64 (no uint64 dtype; 2^63 and 2^63+1 would
    //    collapse to the same f64).
    //  - a Decimal (exact-decimal intent; no object dtype to keep it).
    // And a list of datetime-like scalars builds a datetime column rather
    // than falling through to the generic error.
    let (datetime, integers) = match v.cast::<PyList>() {
        Ok(list) => list_special_cases(list)?,
        Err(_) => (None, Vec::new()),
    };
    if let Some(col) = datetime {
        return Ok(col);
    }
    let check_float_inference = || -> PyResult<()> {
        if !integers.is_empty() {
            Column::i64(integers).convert_lossless(DType::F64).map_err(pyerr)?;
        }
        Ok(())
    };
    if let Some(vv) = applies(sequence_items::<f64>(v, "float64 values"))? {
        check_float_inference()?;
        return Ok(Column::f64(vv));
    }
    if let Some(vv) = applies(sequence_items::<String>(v, "str values"))? {
        return Ok(Column::str(vv));
    }
    // A list containing `None` carries missing values: infer the present values'
    // dtype (bool -> int -> float, like the dense case) and mark each `None` cell
    // `volas.NA`. int/bool keep their dtype (pandas upcasts to float/object).
    if let Some(vv) = applies(sequence_items::<Option<bool>>(v, "bool values"))? {
        if vv.iter().any(Option::is_some) {
            return Ok(Column::bool_from_options(vv));
        }
    }
    if let Some(vv) = applies(sequence_items::<Option<i64>>(v, "int64 values"))? {
        if vv.iter().any(Option::is_some) {
            return Ok(Column::i64_from_options(vv));
        }
    }
    if let Some(vv) = applies(sequence_items::<Option<f64>>(v, "float64 values"))? {
        check_float_inference()?;
        // a float carries missing in-band as NaN (also the all-`None` fallback).
        return Ok(Column::f64(vv.iter().map(|x| x.unwrap_or(f64::NAN)).collect()));
    }
    if let Some(vv) = applies(sequence_items::<Option<String>>(v, "str values"))? {
        return Ok(Column::str_from_options(vv));
    }
    // A list may spell a missing cell other than `None` — `volas.NA`, `pandas.NA`, or a
    // NaT as pandas and NumPy export it: the cell scalar classifier names them, so
    // normalise them to `None` and retry, and `to_list()` / `to_numpy()` /
    // `to_pandas()` output round-trips back into a frame.
    if let Ok(list) = v.cast::<PyList>() {
        let py = v.py();
        let missing = |item: &Bound<'_, PyAny>| -> PyResult<bool> {
            Ok(!item.is_none() && CellScalar::of(item)?.is_missing_symbol())
        };
        let flags = list.iter().map(|item| missing(&item)).collect::<PyResult<Vec<bool>>>()?;
        if flags.contains(&true) {
            let items: Vec<Bound<'_, PyAny>> = list
                .iter()
                .zip(flags)
                .map(|(item, missing)| if missing { py.None().into_bound(py) } else { item })
                .collect();
            let normalized = PyList::new(py, items)?;
            return pyany_to_column(normalized.as_any());
        }
    }
    Err(PyTypeError::new_err(
        "column values must be a 1-D numeric array, a list of numbers, or a list of strings",
    ))
}

/// Resolve masked and object-array scalars before dtype inference can invoke
/// a numeric conversion.
fn normalize_list_scalars<'py>(list: &Bound<'py, PyList>) -> PyResult<Option<Bound<'py, PyList>>> {
    let mut items = list.iter();
    for (i, item) in items.by_ref().enumerate() {
        if let Some(value) = normalize_list_cell(&item)? {
            let normalized = list.get_slice(0, i);
            normalized.append(value)?;
            for item in items {
                normalized.append(normalize_list_cell(&item)?.unwrap_or(item))?;
            }
            return Ok(Some(normalized));
        }
    }
    Ok(None)
}

fn normalize_list_cell<'py>(item: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Ok(array) = item.cast::<PyUntypedArray>() else { return Ok(None) };
    if array.ndim() != 0 {
        return Err(PyTypeError::new_err("column list elements must be scalars"));
    }
    crate::cell_scalar::normalize_numpy_scalar(array)
}

/// Whether `v` supports the sequence protocol (`PySequence_Check`: any object with
/// `__getitem__` but a `dict`) — what a Rust `Vec` extraction reads as a sequence,
/// whether or not it is registered as a `collections.abc.Sequence`.
fn is_sequence(v: &Bound<'_, PyAny>) -> bool {
    // SAFETY: `v` is a live Python object, borrowed for the call; the check runs no
    // Python code and cannot fail.
    unsafe { pyo3::ffi::PySequence_Check(v.as_ptr()) == 1 }
}

/// Missing-value flags: a NumPy bool array read by value ([`numpy_bools`]), any other
/// sequence of bools item by item.
pub(crate) fn missing_flags(v: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
    match numpy_bools(v)? {
        Some(flags) => Ok(flags),
        None => sequence_items(v, "missing-value flags"),
    }
}

/// Copy a supported native numeric dtype through the checked NumPy layout.
fn native_numeric_column(v: &Bound<'_, PyAny>) -> PyResult<Option<Column>> {
    if let Some(a) = numpy_input::<f64>(v)? {
        return Ok(Some(Column::f64(a.into_vec()?)));
    }
    if let Some(a) = numpy_input::<f32>(v)? {
        return Ok(Some(Column::f32(a.into_vec()?)));
    }
    if let Some(a) = numpy_input::<i64>(v)? {
        return Ok(Some(Column::i64(a.into_vec()?)));
    }
    if let Some(a) = numpy_input::<i32>(v)? {
        return Ok(Some(Column::i32(a.into_vec()?)));
    }
    Ok(None)
}

/// The NumPy array kinds the typed fast paths cannot take exactly:
/// an unsigned array widens to int64 when every value fits (`uint64` past
/// `i64::MAX` raises — volas has no uint64), an `object` array is read as the list
/// of its Python values (so the list guards for Decimal / big ints / mixed
/// int+float apply), and a complex array raises (no complex dtype). `None` for
/// every other value. A NumPy array is read by its own dtype, shape and methods — a
/// subclass's overrides take no part; any other object with a `dtype` by its attributes.
fn exact_array_kind(v: &Bound<'_, PyAny>) -> PyResult<Option<Column>> {
    if let Ok(array) = v.cast::<PyUntypedArray>() {
        let dtype = array.dtype();
        return array_kind_column(v, dtype.kind(), dtype.itemsize(), Some(array.ndim()));
    }
    let Some(kind) = crate::array_like::dtype_kind(v)? else { return Ok(None) };
    let Some(size) = v.getattr("dtype")?.getattr_opt("itemsize")? else { return Ok(None) };
    array_kind_column(v, kind, size.extract()?, None)
}

/// [`exact_array_kind`] for a value of dtype `kind` / `size`: `ndim` is a NumPy array's
/// own (`None` for another object, read then through its attributes and methods).
fn array_kind_column(v: &Bound<'_, PyAny>, kind: u8, size: usize, ndim: Option<usize>) -> PyResult<Option<Column>> {
    let ndarray = ndim.is_some();
    let widened = |values: Vec<i64>| Ok(Some(Column::i64(values)));
    // the int64 values are admitted before any narrower value is read
    let int64_storage = || volas_core::reserve_rows::<i64>(v.cast::<PyUntypedArray>()?.len(), "NumPy values").map_err(pyerr);
    match kind {
        b'c' => Err(no_complex_dtype()),
        b'm' => Err(no_timedelta_dtype()),
        b'O' if ndarray => {
            admit_cells(declared_cells(v)?, LIST_SLOT, "NumPy values")?;
            pyany_to_column(&ndarray_method(v, "tolist", &[], None)?).map(Some)
        }
        b'O' if crate::array_like::rank(v)? != Some(1) => Err(column_rank_error()),
        b'O' => {
            admit_cells(declared_cells(v)?, LIST_SLOT, "NumPy values")?;
            pyany_to_column(&v.call_method0("tolist")?).map(Some)
        }
        // a NumPy unsigned array widens in Rust; another object through its own cast
        b'u' if ndarray && size < 8 => {
            let mut values = int64_storage()?;
            if let Some(a) = numpy_input::<u32>(v)? {
                values.extend(a.values().iter().map(|&x| i64::from(x)));
            } else if let Some(a) = numpy_input::<u16>(v)? {
                values.extend(a.values().iter().map(|&x| i64::from(x)));
            } else {
                let a = numpy_input::<u8>(v)?.ok_or_else(column_rank_error)?;
                values.extend(a.values().iter().map(|&x| i64::from(x)));
            }
            widened(values)
        }
        b'u' if size < 8 => {
            admit_cells(declared_cells(v)?, 8, "NumPy values")?;
            pyany_to_column(&v.call_method1("astype", ("int64",))?).map(Some)
        }
        // another uint64 array-like (a pandas Series) as the NumPy array of its values,
        // admitted by the range check below — its own cast to int64 would wrap
        b'u' if !ndarray => {
            admit_cells(declared_cells(v)?, 8, "NumPy values")?;
            pyany_to_column(&v.py().import("numpy")?.call_method1("asarray", (v,))?).map(Some)
        }
        b'u' => {
            let mut values = int64_storage()?;
            let a = numpy_input::<u64>(v)?
                .ok_or_else(|| PyTypeError::new_err("column values must be a 1-D array"))?;
            for &x in a.values() {
                values.push(i64::try_from(x).map_err(|_| int64_overflow())?);
            }
            widened(values)
        }
        _ => Ok(None),
    }
}

pub(crate) fn no_complex_dtype() -> PyErr {
    PyTypeError::new_err("complex values have no volas dtype; take .real / .imag / abs() explicitly")
}

/// The error for a duration (`np.timedelta64`, `datetime.timedelta`) given as a
/// column value: volas has no timedelta dtype, and a duration is never read as a
/// bare number of its unit.
pub(crate) fn no_timedelta_dtype() -> PyErr {
    PyTypeError::new_err(
        "timedelta values have no volas dtype; convert them explicitly, e.g. \
         arr / np.timedelta64(1, 's') for float seconds or arr.astype('int64') for \
         integer counts of the array's unit",
    )
}

/// The error for an integer past int64 (volas has no uint64 / big-int dtype).
fn int64_overflow() -> PyErr {
    PyOverflowError::new_err(
        "integer does not fit int64 (volas has no uint64); pass floats explicitly \
         if lossy float64 is acceptable",
    )
}

fn column_rank_error() -> PyErr {
    PyTypeError::new_err("column values must be a 1-D array")
}

fn column_array<'a, 'py>(v: &'a Bound<'py, PyAny>) -> PyResult<Option<&'a Bound<'py, PyUntypedArray>>> {
    let array = v.cast::<PyUntypedArray>().ok();
    if array.is_some_and(|array| array.ndim() != 1) {
        return Err(column_rank_error());
    }
    Ok(array)
}

/// Resolve datetime lists and reject scalars with no supported dtype. Keep the
/// integers so a list that actually infers float64 can check their exactness.
fn list_special_cases(list: &Bound<'_, PyList>) -> PyResult<(Option<Column>, Vec<i64>)> {
    let mut all_datetime = !list.is_empty();
    let mut any_present = false;
    let mut ints = Vec::new();
    // Missing cells other than `None`: a NaT is a present datetime kind, any other
    // missing symbol (`volas.NA`, `pandas.NA`) decides no dtype, like `None`.
    let mut missing = Vec::new();
    for (i, item) in list.iter().enumerate() {
        if item.is_none() {
            continue;
        }
        if item.is_exact_instance_of::<pyo3::types::PyFloat>()
            || item.is_exact_instance_of::<pyo3::types::PyString>()
        {
            any_present = true;
            all_datetime = false;
            continue;
        }
        if !item.is_exact_instance_of::<pyo3::types::PyInt>() {
            let scalar = CellScalar::of(&item)?;
            if scalar.is_missing_symbol() {
                missing.push(i);
                any_present |= scalar.is_missing_instant();
                continue;
            }
            if scalar.is_instant() {
                any_present = true;
                continue;
            }
        }
        any_present = true;
        all_datetime = false;
        // An integer element (a Python int or a NumPy integer) that does not fit
        // i64 has no exact volas representation (no uint64) -> error per item, so
        // a valid [int, None, ...] list with in-range ints is untouched.
        if let Some(integer) = crate::convert::index_integer(&item)? {
            ints.push(integer.extract::<i64>().map_err(|_| int64_overflow())?);
        }
    }
    if all_datetime && any_present {
        // a list of datetime scalars (python datetime/date, pd.Timestamp,
        // volas.Timestamp, np.datetime64) infers a datetime column, like pandas.
        // Every missing cell becomes the NaT slot.
        let mut ns = Vec::with_capacity(list.len());
        for (i, item) in list.iter().enumerate() {
            if item.is_none() || missing.binary_search(&i).is_ok() {
                ns.push(i64::MIN);
            } else {
                ns.push(crate::scalar::parse_ts(&item)?);
            }
        }
        return Ok((Some(Column::datetime(ns)), ints));
    }
    Ok((None, ints))
}

#[cfg(test)]
mod tests {
    use super::aliased;
    use std::collections::HashSet;

    /// Whether two cells of `shape` stepping `strides` share an address, by listing them.
    fn listed(shape: [usize; 2], strides: [isize; 2]) -> bool {
        let mut seen = HashSet::new();
        for i in 0..shape[0] as isize {
            for j in 0..shape[1] as isize {
                if !seen.insert(i * strides[0] + j * strides[1]) {
                    return true;
                }
            }
        }
        false
    }

    #[test]
    fn the_overlap_rule_agrees_with_listing_every_address() {
        for rows in 0..7 {
            for columns in 0..7 {
                for a in -13..=13 {
                    for b in -13..=13 {
                        for size in [1, 4, 8] {
                            let strides = [a * size, b * size];
                            assert_eq!(aliased(&[rows, columns], &strides), listed([rows, columns], strides), "{rows}x{columns} {strides:?}");
                        }
                    }
                }
            }
        }
        assert!(!aliased(&[3, 2], &[16, 24]), "interleaved spans hold each cell once");
        assert!(aliased(&[3, 2], &[8, 16]), "cells (2, 0) and (0, 1) meet");
    }
}
