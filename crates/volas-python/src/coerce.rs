//! Coerce Python objects into volas columns / dtypes for construction.

use numpy::{Element, PyArray1, PyArray2, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray1, PyReadwriteArray2, PyUntypedArray, PyUntypedArrayMethods};

use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyList;
use volas_core::{datetime, Column, DType};

#[allow(unused_imports)]
use crate::*;
use crate::array_like::NumpyKind;
use crate::sequence::{admit_cells, declared_cells, listed, sequence_items, LIST_SLOT};

/// A NumPy element type every bit pattern of which is a value of the type — what Rust
/// may read out of a foreign buffer as it is. `bool` is not one (a byte other than 0 /
/// 1 is no Rust `bool`): bool arrays are read by byte value ([`numpy_bools`]).
pub(crate) trait Plain: Element + Copy {
    /// The NumPy kind of the type.
    const KIND: NumpyKind;
    /// The value whose bytes are this one's in reverse order.
    fn swapped(self) -> Self;
}

macro_rules! plain {
    ($($t:ty => $kind:ident),* $(,)?) => {$(
        impl Plain for $t {
            const KIND: NumpyKind = NumpyKind::$kind;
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

bits!(i64, i32, i16, i8, u64, u32, u16, u8);
plain!(f64 => Float, f32 => Float, i64 => Signed, i32 => Signed, i16 => Signed, i8 => Signed, u64 => Unsigned, u32 => Unsigned, u16 => Unsigned, u8 => Unsigned);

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
        && NumpyKind::of_dtype(&dtype) == T::KIND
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
fn datetime_array_column(values: &Bound<'_, PyUntypedArray>) -> PyResult<Column> {
    let (unit, count) = numpy_time_dtype(&values.dtype().into_any())?;
    let counts = numpy_time_counts(values)?;
    let values = numpy_input::<i64>(&counts)?
        .ok_or_else(column_rank_error)?;
    let ns = datetime::datetime64_values_to_ns(values.values(), &unit, count).map_err(pyerr)?;
    Ok(Column::datetime(ns))
}

pub(crate) fn datetime_array_like_column(obj: &Bound<'_, PyAny>) -> PyResult<Option<Column>> {
    if crate::array_like::dtype_kind(obj)? != Some(NumpyKind::Instant) {
        return Ok(None);
    }
    let values = if let Some(values) = obj.getattr_opt("values")?
        .and_then(|values| values.cast_into::<PyUntypedArray>().ok())
    {
        values
    } else {
        // A pandas DatetimeArray also implements NumPy's array protocol.
        // Its base dtype carries the native unit without the display zone.
        admit_cells(declared_cells(obj)?, 8, "NumPy values")?;
        let base = obj.getattr("dtype")?.getattr_opt("base")?
            .ok_or_else(column_value_error)?;
        obj.py().import("numpy")?.call_method1("asarray", (obj, base))?
            .cast_into::<PyUntypedArray>()?
    };
    datetime_array_column(&values).map(Some)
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

/// The single column-cast dtype owner shared by `Series.astype`, `DataFrame.astype`,
/// and `DataFrame(..., dtype=...)`: datetime targets carry their epoch unit so
/// numeric columns scale by unit while text / datetime columns parse or pass through.
#[derive(Clone, Copy)]
pub(crate) enum CastTarget {
    Datetime(&'static str),
    DType(DType),
}

impl CastTarget {
    pub(crate) fn parse(s: &str) -> PyResult<Self> {
        match datetime_unit_of(s) {
            Some(unit) => Ok(Self::Datetime(unit)),
            None => Ok(Self::DType(parse_dtype(s)?)),
        }
    }

    pub(crate) fn target_dtype(self) -> DType {
        match self {
            Self::Datetime(_) => DType::Datetime,
            Self::DType(dt) => dt,
        }
    }

    pub(crate) fn cast(self, col: &Column) -> PyResult<Column> {
        match self {
            Self::Datetime(unit) => match col.view() {
                volas_core::ColumnView::Datetime(_) | volas_core::ColumnView::Str(_, _) => {
                    col.to_datetime().map_err(pyerr)
                }
                _ => col.epoch_to_datetime(unit).map_err(pyerr),
            },
            Self::DType(dt) => col.cast(dt).map_err(pyerr),
        }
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

/// Hard upper bound on internal coercion stage transitions (defence in depth).
pub(crate) const MAX_COERCE_DEPTH: u8 = 4;

/// Bounded depth token for internal coercion stages.
#[derive(Clone, Copy)]
pub(crate) struct CoerceDepth(u8);

impl CoerceDepth {
    pub(crate) const ROOT: Self = Self(0);

    pub(crate) fn descend(self) -> PyResult<Self> {
        let next = self.0.saturating_add(1);
        if next > MAX_COERCE_DEPTH {
            return Err(PyValueError::new_err(format!("column conversion exceeded maximum nesting depth ({MAX_COERCE_DEPTH})")));
        }
        Ok(Self(next))
    }
}

/// Require an exact Python `list` from an external conversion method (e.g. `tolist()`).
pub(crate) fn expect_list<'a, 'py>(raw: &'a Bound<'py, PyAny>, source: &str) -> PyResult<&'a Bound<'py, PyList>> {
    raw.cast_exact::<PyList>().map_err(|_| PyTypeError::new_err(format!("{source} must return a list")))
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
    masked_array_column_at(v, CoerceDepth::ROOT)
}

fn masked_array_column_at(v: &Bound<'_, PyAny>, depth: CoerceDepth) -> PyResult<Option<Column>> {
    match crate::masked_array::MaskedArrayPlan::inspect(v)? {
        Some(plan) => plan.build(depth).map(Some),
        None => Ok(None),
    }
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

/// Stage 0: convert any accepted Python column input into a [`Column`] through a
/// finite, monotone staged pipeline (Stage 0 → Stage 1 ndarray/array-like → Stage 2 list).
pub(crate) fn pyany_to_column(v: &Bound<'_, PyAny>) -> PyResult<Column> {
    let depth = CoerceDepth::ROOT;
    if let Ok(list) = v.cast_exact::<PyList>() {
        return list_to_column_at(list, depth.descend()?);
    }
    if let Ok(t) = v.cast_exact::<pyo3::types::PyTuple>() {
        return list_to_column_at(&PyList::new(v.py(), t)?, depth.descend()?);
    }
    // A volas Series clones its Column directly (preserving dtype + volas.NA).
    if let Some(s) = borrowed::<PySeries>(v)? {
        return Ok(s.inner.data().clone());
    }
    if crate::sequence::is_binary_scalar(v) {
        return Err(PyTypeError::new_err("bytes have no volas dtype; decode them to str, or pass a list of integers"));
    }
    if let Ok(array) = v.cast::<PyUntypedArray>() {
        if array.ndim() != 1 {
            return Err(column_rank_error());
        }
        if !v.is_exact_instance_of::<PyUntypedArray>() {
            if let Some(col) = masked_array_column_at(v, depth)? {
                return Ok(col);
            }
        }
        return plain_ndarray_to_column(array, depth.descend()?);
    }
    let rank = crate::array_like::rank(v)?;
    if rank.is_some_and(|r| r != 1) {
        return Err(column_rank_error());
    }
    if let Some(method) = v.getattr_opt("__arrow_c_array__")? {
        return crate::arrow::column_from_arrow_method(
            &method, volas_arrow::ImportOptions { copy: true, max_bytes: None },
        );
    }
    if let Some(plan) = crate::pandas::PandasColumnPlan::for_array_like(v)? {
        return crate::frame_input::ColumnPlan::build(plan, volas_core::host_memory());
    }
    if let Some(col) = datetime_array_like_column(v)? {
        return Ok(col);
    }
    if let Some(col) = array_like_kind_column(v, rank, depth)? {
        return Ok(col);
    }
    // Any other 1-D sequence (`deque`, `range`, pandas object, list subclass, custom
    // `__getitem__`) lowers once into a plain list; `range` reads integers directly.
    if crate::sequence::is_sequence(v)? {
        if v.is_instance_of::<pyo3::types::PyRange>() {
            // A real range's length can overflow independently of its values.
            // Read the length outside numeric probing so that error propagates.
            let len = v.len()?;
            let values = sequence_items::<i64>(v, "int64 values").map_err(|error| {
                if error.is_instance_of::<PyOverflowError>(v.py()) { int64_overflow() } else { error }
            })?;
            return Ok(if len == 0 { Column::f64(Vec::new()) } else { Column::i64(values) });
        }
        return list_to_column_at(&listed(v)?, depth.descend()?);
    }
    Err(column_value_error())
}

/// Stage 1: convert a 1-D NumPy ndarray (never a MaskedArray) into a [`Column`].
pub(crate) fn plain_ndarray_to_column(array: &Bound<'_, PyUntypedArray>, depth: CoerceDepth) -> PyResult<Column> {
    let v = array.as_any();
    if let Some(col) = native_numeric_column(v)? { return Ok(col); }
    if let Some(bits) = numpy_bools(v)? { return Ok(Column::bool(bits)); }
    match NumpyKind::of_dtype(&array.dtype()) {
        NumpyKind::Instant => datetime_array_column(array),
        NumpyKind::Complex => Err(no_complex_dtype()),
        NumpyKind::Duration => Err(no_timedelta_dtype()),
        NumpyKind::Object => {
            admit_cells(Some(array.len()), LIST_SLOT, "NumPy values")?;
            if array.len() > 1 && array.strides()[0] == 0 {
                let idx = 0usize.into_pyobject(v.py())?.into_any();
                let first = ndarray_method(v, "item", &[idx], None)?;
                let cell = normalize_list_cell(&first)?.unwrap_or(first);
                if let Ok(s) = cell.cast::<pyo3::types::PyString>() {
                    return crate::sequence::repeated_str_column(s, array.len());
                }
            }
            let raw = ndarray_method(v, "tolist", &[], None)?;
            list_to_column_at(expect_list(&raw, "tolist()")?, depth.descend()?)
        }
        NumpyKind::Unsigned => unsigned_ndarray_column(array),
        NumpyKind::Signed if array.dtype().itemsize() == 1 => narrow_signed_column::<i8>(array),
        NumpyKind::Signed if array.dtype().itemsize() == 2 => narrow_signed_column::<i16>(array),
        NumpyKind::Binary => Err(binary_numpy_dtype_error("")),
        NumpyKind::Text => crate::sequence::numpy_str_column(array),
        _ => list_to_column_at(&listed(v)?, depth.descend()?),
    }
}

/// Stage 2: infer a column from a Python `list`, running each normalization pass at most once.
pub(crate) fn list_to_column(list: &Bound<'_, PyList>) -> PyResult<Column> {
    list_to_column_at(list, CoerceDepth::ROOT.descend()?)
}

fn list_to_column_at(list: &Bound<'_, PyList>, _depth: CoerceDepth) -> PyResult<Column> {
    let list = normalize_list_scalars(list)?.unwrap_or_else(|| list.clone());
    if let Some(col) = infer_list_column(&list)? { return Ok(col); }
    if let Some(normalized) = normalize_missing_symbols(&list)? {
        if let Some(col) = infer_list_column(&normalized)? { return Ok(col); }
    }
    Err(column_value_error())
}

fn infer_list_column(list: &Bound<'_, PyList>) -> PyResult<Option<Column>> {
    let v = list.as_any();
    // A Python list infers its dtype like pandas/NumPy: all-bool -> bool, all-int
    // -> int64, else float64 (empty -> float64). Bool / int are tried before float
    // because a strict bool/int extraction won't match a float list.
    if let Some(vv) = applies(sequence_items::<bool>(v, "bool values"))? {
        if !vv.is_empty() {
            return Ok(Some(Column::bool(vv)));
        }
    }
    if let Some(vv) = applies(sequence_items::<crate::cell_scalar::ListInt>(v, "int64 values"))? {
        if !vv.is_empty() {
            return Ok(Some(Column::i64(vv.into_iter().map(|x| x.0).collect())));
        }
    }
    // Values with NO exact volas representation must error, never silently
    // demote to lossy float64:
    //  - a python int beyond i64 (no uint64 dtype; 2^63 and 2^63+1 would
    //    collapse to the same f64).
    //  - a Decimal (exact-decimal intent; no object dtype to keep it).
    // And a list of datetime-like scalars builds a datetime column rather
    // than falling through to the generic error.
    let (datetime, integers) = list_special_cases(list)?;
    if let Some(col) = datetime {
        return Ok(Some(col));
    }
    let check_float_inference = || -> PyResult<()> {
        if !integers.is_empty() {
            Column::i64(integers).convert_lossless(DType::F64).map_err(pyerr)?;
        }
        Ok(())
    };
    if let Some(vv) = applies(sequence_items::<f64>(v, "float64 values"))? {
        check_float_inference()?;
        return Ok(Some(Column::f64(vv)));
    }
    if let Some(col) = crate::sequence::str_column_from_list(list)? {
        return Ok(Some(col));
    }
    // A list containing `None` carries missing values: infer the present values'
    // dtype (bool -> int -> float, like the dense case) and mark each `None` cell
    // `volas.NA`. int/bool keep their dtype (pandas upcasts to float/object).
    if let Some(vv) = applies(sequence_items::<Option<bool>>(v, "bool values"))? {
        if vv.iter().any(Option::is_some) {
            return Ok(Some(Column::bool_from_options(vv)));
        }
    }
    if let Some(vv) = applies(sequence_items::<Option<crate::cell_scalar::ListInt>>(v, "int64 values"))? {
        if vv.iter().any(Option::is_some) {
            return Ok(Some(Column::i64_from_options(vv.into_iter().map(|x| x.map(|i| i.0)))));
        }
    }
    if let Some(vv) = applies(sequence_items::<Option<f64>>(v, "float64 values"))? {
        check_float_inference()?;
        // a float carries missing in-band as NaN (also the all-`None` fallback).
        return Ok(Some(Column::f64(vv.iter().map(|x| x.unwrap_or(f64::NAN)).collect())));
    }
    if let Some(col) = crate::sequence::optional_str_column_from_list(list)? {
        return Ok(Some(col));
    }
    Ok(None)
}

fn normalize_missing_symbols<'py>(list: &Bound<'py, PyList>) -> PyResult<Option<Bound<'py, PyList>>> {
    let py = list.py();
    let missing = |item: &Bound<'_, PyAny>| -> PyResult<bool> {
        Ok(!item.is_none() && CellScalar::of(item)?.is_missing_symbol())
    };
    let flags = list.iter().map(|item| missing(&item)).collect::<PyResult<Vec<bool>>>()?;
    if !flags.contains(&true) {
        return Ok(None);
    }
    let items: Vec<Bound<'_, PyAny>> = list
        .iter()
        .zip(flags)
        .map(|(item, missing)| if missing { py.None().into_bound(py) } else { item })
        .collect();
    PyList::new(py, items).map(Some)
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

pub(crate) fn normalize_list_cell<'py>(item: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Ok(array) = item.cast::<PyUntypedArray>() else { return Ok(None) };
    if array.ndim() != 0 {
        return Err(PyTypeError::new_err("column list elements must be scalars"));
    }
    crate::cell_scalar::normalize_numpy_scalar(array).map(Some)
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

/// Widen a signed NumPy dtype narrower than volas's smallest integer column.
fn narrow_signed_column<T: Plain + Into<i64>>(array: &Bound<'_, PyUntypedArray>) -> PyResult<Column> {
    let input = numpy_input::<T>(array.as_any())?.ok_or_else(column_value_error)?;
    let mut values = volas_core::reserve_rows::<i64>(array.len(), "NumPy values").map_err(pyerr)?;
    values.extend(input.values().iter().copied().map(Into::into));
    Ok(Column::i64(values))
}

/// The refusal of a NumPy byte-string or void value (`context` names a masked array),
/// array or scalar alike; it names the kind only, never the stored bytes.
pub(crate) fn binary_numpy_dtype_error(context: &str) -> PyErr {
    PyTypeError::new_err(format!(
        "{context}NumPy byte-string and void values hold bytes, and bytes have no volas dtype"
    ))
}

/// Widen a 1-D unsigned NumPy array (`uint8`/`uint16`/`uint32`/`uint64`) into an
/// exact `int64` column in Rust (`uint64` past `i64::MAX` raises `OverflowError`).
fn unsigned_ndarray_column(array: &Bound<'_, PyUntypedArray>) -> PyResult<Column> {
    let v = array.as_any();
    let mut values = volas_core::reserve_rows::<i64>(array.len(), "NumPy values").map_err(pyerr)?;
    if let Some(a) = numpy_input::<u32>(v)? {
        values.extend(a.values().iter().map(|&x| i64::from(x)));
    } else if let Some(a) = numpy_input::<u16>(v)? {
        values.extend(a.values().iter().map(|&x| i64::from(x)));
    } else if let Some(a) = numpy_input::<u8>(v)? {
        values.extend(a.values().iter().map(|&x| i64::from(x)));
    } else {
        let Some(a) = numpy_input::<u64>(v)? else {
            return Err(column_rank_error()); // LCOV_EXCL_LINE
        };
        for &x in a.values() {
            values.push(i64::try_from(x).map_err(|_| int64_overflow())?);
        }
    }
    Ok(Column::i64(values))
}

/// Non-ndarray array-like objects exposing a `dtype` attribute (`pandas.Series` /
/// `Index`, custom array-likes): complex and timedelta raise, 1-D `object` lowers once
/// via an exact `PyList` from `tolist()` into Stage 2, and unsigned array-likes convert
/// once via `numpy.asarray` to a 1-D unsigned ndarray widened by [`unsigned_ndarray_column`].
fn array_like_kind_column(v: &Bound<'_, PyAny>, rank: Option<usize>, depth: CoerceDepth) -> PyResult<Option<Column>> {
    let Some(kind) = crate::array_like::dtype_kind(v)? else { return Ok(None) };
    let Some(_size) = v.getattr("dtype")?.getattr_opt("itemsize")? else { return Ok(None) };
    match kind {
        NumpyKind::Complex => Err(no_complex_dtype()),
        NumpyKind::Duration => Err(no_timedelta_dtype()),
        NumpyKind::Object if rank != Some(1) => Err(column_rank_error()),
        NumpyKind::Object => {
            admit_cells(declared_cells(v)?, LIST_SLOT, "NumPy values")?;
            let raw = v.call_method0("tolist")?;
            let list = expect_list(&raw, "tolist()")?;
            list_to_column_at(list, depth.descend()?).map(Some)
        }
        NumpyKind::Unsigned => {
            admit_cells(declared_cells(v)?, 8, "NumPy values")?;
            let raw = v.py().import("numpy")?.call_method1("asarray", (v,))?;
            let array = raw.cast::<PyUntypedArray>()?;
            if array.ndim() != 1 {
                return Err(column_rank_error());
            }
            if NumpyKind::of_dtype(&array.dtype()) != NumpyKind::Unsigned {
                return Err(PyTypeError::new_err(
                    "unsigned array-like must convert to a 1-D unsigned NumPy array",
                ));
            }
            unsigned_ndarray_column(array).map(Some)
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
pub(crate) fn int64_overflow() -> PyErr {
    PyOverflowError::new_err(
        "integer does not fit int64 (volas has no uint64); pass floats explicitly \
         if lossy float64 is acceptable",
    )
}

fn column_rank_error() -> PyErr {
    PyTypeError::new_err("column values must be a 1-D array")
}

pub(crate) fn column_value_error() -> PyErr {
    PyTypeError::new_err(
        "column values must be a 1-D numeric array, a list of numbers, or a list of strings",
    )
}

/// Resolve datetime lists and reject scalars with no supported dtype. Keep the
/// integers so a list that actually infers float64 can check their exactness.
fn list_special_cases(list: &Bound<'_, PyList>) -> PyResult<(Option<Column>, Vec<i64>)> {
    let mut all_datetime = !list.is_empty();
    let mut any_present = false;
    let mut ints = Vec::new();
    for item in list.iter() {
        if item.is_none() {
            continue;
        }
        if item.is_exact_instance_of::<pyo3::types::PyString>() {
            any_present = true;
            all_datetime = false;
            continue;
        }
        if !item.is_exact_instance_of::<pyo3::types::PyInt>() {
            let scalar = CellScalar::of(&item)?;
            if scalar.is_missing_symbol() || scalar.is_float_nan()? {
                // Only NaT carries datetime dtype evidence among missing cells.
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
        for item in list.iter() {
            let scalar = CellScalar::of(&item)?;
            if scalar.is_missing_symbol() || scalar.is_float_nan()? {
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
    use super::{aliased, CoerceDepth, MAX_COERCE_DEPTH};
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

    #[test]
    fn coerce_depth_guard_refuses_past_limit() {
        let mut depth = CoerceDepth::ROOT;
        for _ in 0..MAX_COERCE_DEPTH {
            depth = depth.descend().expect("within limit");
        }
        assert!(depth.descend().is_err(), "past limit must error");
    }
}
