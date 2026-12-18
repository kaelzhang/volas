//! NumPy arrays read into Rust where NumPy says their elements are — the one way NumPy
//! data reaches Rust in this crate: an array's own buffer as a `[T]` when it is one,
//! otherwise element by element at its byte strides and in its byte order, straight
//! into the one output its caller admits.

use numpy::{
    Element, PyArray1, PyArrayDescr, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray1,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::prelude::*;

use crate::array_like::NumpyKind;
use crate::errors::pyerr;

/// A NumPy element type every bit pattern of which is a value of the type — what Rust
/// may read out of a foreign buffer as it is. `bool` is not one (a byte other than 0 /
/// 1 is no Rust `bool`): bool arrays are read by byte value ([`numpy_bools`]).
pub(crate) trait Plain: Element + Copy {
    /// The NumPy kind of the type.
    const KIND: NumpyKind;
    /// The value whose bytes are this one's in reverse order.
    fn swapped(self) -> Self;

    /// Whether `array` is a 1-D array of this type stored in the other byte order:
    /// its values are this type's with their bytes reversed ([`Self::swapped`]).
    fn swapped_layout(array: &Bound<'_, PyUntypedArray>) -> bool {
        let dtype = array.dtype();
        array.ndim() == 1
            && NumpyKind::of_dtype(&dtype) == Self::KIND
            && dtype.itemsize() == std::mem::size_of::<Self>()
            && is_other_byte_order(&dtype)
    }
}

/// Whether `dtype` stores its values in the byte order other than this machine's.
pub(crate) fn is_other_byte_order(dtype: &Bound<'_, PyArrayDescr>) -> bool {
    dtype.byteorder()
        == if cfg!(target_endian = "little") {
            b'>'
        } else {
            b'<'
        }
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
/// Rust in this crate ([`numpy_input`] and [`NumpyInput::from_untyped`]). Its values are
/// read **where NumPy says they are** — the array's own buffer as a `[T]` when it is one
/// (contiguous, aligned, native order), otherwise element by element at the array's byte
/// strides and in its byte order ([`Strided`]) — straight into whatever the caller builds
/// from them: no intermediate copy is ever made, so the one output the caller admits is
/// all that is live. No Python method of the array (a subclass may override `copy`,
/// `astype`, `view`, `__array__` …) takes part.
pub(crate) struct NumpyInput<'py, T: Plain> {
    layout: Layout,
    /// Active borrow/liveness guard held for the duration of the read.
    _guard: Guard<'py, T>,
}

#[allow(dead_code)] // RAII borrow/liveness guard kept alive while `layout.data` is read.
enum Guard<'py, T: Element> {
    Typed(PyReadonlyArray1<'py, T>),
    Untyped(ReadGuard<'py>),
}

/// Where an admitted array's elements are: `len` of them from `data`, `stride` bytes
/// apart, byte-swapped when `swapped`; `regular` when they are a `[T]` as they are.
#[derive(Clone, Copy)]
struct Layout {
    data: *const u8,
    len: usize,
    stride: isize,
    swapped: bool,
    regular: bool,
}

impl Layout {
    /// Element `i < len`, read unaligned where NumPy says it is, in this machine's order.
    #[inline]
    fn at<T: Plain>(&self, i: usize) -> T {
        assert!(
            i < self.len,
            "strided index {i} out of bounds for length {}",
            self.len
        );
        // SAFETY: `i < self.len`, `(self.len - 1) * self.stride` fits in `isize`
        // (`check_stride_range`), `itemsize == size_of::<T>()`, and the owning
        // `NumpyInput` holds the live array guard. `T: Plain` accepts any bit pattern
        // and is read without assuming alignment.
        let value = unsafe {
            self.data
                .offset(i as isize * self.stride)
                .cast::<T>()
                .read_unaligned()
        };
        if self.swapped {
            value.swapped()
        } else {
            value
        }
    }
}

/// An admitted array's values in its logical order: its own buffer as a slice, or read
/// element by element where NumPy describes them ([`Strided`]).
pub(crate) enum NumpyValues<'a, T> {
    Regular(&'a [T]),
    Strided(Strided<'a, T>),
}

/// The values of an array whose elements are not a `[T]` as they are (any stride,
/// unaligned, the other byte order), read one at a time, unaligned, byte-swapped when
/// the array's order is not this machine's.
#[derive(Clone)]
pub(crate) struct Strided<'a, T> {
    layout: Layout,
    next: usize,
    _input: std::marker::PhantomData<&'a T>,
}

impl<T: Plain> Strided<'_, T> {
    /// Element `i < len`, read unaligned where NumPy says it is, in this machine's order.
    #[inline]
    fn at(&self, i: usize) -> T {
        self.layout.at(i)
    }

    /// Every value mapped by `f` into `out`, through a counted loop (no per-element
    /// capacity check: `out` has room for them all).
    #[inline]
    fn extend_into<U>(&self, out: &mut Vec<U>, mut f: impl FnMut(T) -> U) {
        out.extend((self.next..self.layout.len).map(|i| f(self.at(i))));
    }
}

impl<T: Plain> Iterator for Strided<'_, T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<T> {
        if self.next == self.layout.len {
            return None;
        }
        let value = self.at(self.next);
        self.next += 1;
        Some(value)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.layout.len - self.next;
        (left, Some(left))
    }
}

impl<T: Plain> ExactSizeIterator for Strided<'_, T> {}

impl<'py, T: Plain> NumpyInput<'py, T> {
    /// Admit a 1-D NumPy array of `T` (native or byte-swapped); `None` for any other value.
    pub(crate) fn inspect(v: &Bound<'py, PyAny>) -> PyResult<Option<Self>> {
        numpy_input(v)
    }

    /// Admit any 1-D `PyUntypedArray` whose item width matches `size_of::<T>()`,
    /// validating rank, itemsize, and stride addressability and acquiring a read guard.
    pub(crate) fn from_untyped(array: &Bound<'py, PyUntypedArray>, source: &str) -> PyResult<Self> {
        if array.ndim() != 1 {
            return Err(crate::errors::val_err(format!(
                "{source} must be a 1-D NumPy array, got {}-D",
                array.ndim()
            )));
        }
        let dtype = array.dtype();
        let expected = std::mem::size_of::<T>();
        if dtype.itemsize() != expected {
            return Err(crate::errors::val_err(format!(
                "{source} itemsize {} does not match expected width {expected}",
                dtype.itemsize()
            )));
        }
        let len = array.len();
        let stride = array.strides()[0];
        check_stride_range(len, stride, source)?;
        let guard = ReadGuard::acquire(array)?;
        let swapped = is_other_byte_order(&dtype);
        // SAFETY: `array` is a live 1-D NumPy array held by `guard`; `ndim == 1`,
        // `itemsize == size_of::<T>()`, and `check_stride_range` have all succeeded.
        let data = unsafe {
            (*array.as_array_ptr())
                .fields
                .data
                .cast::<u8>()
                .cast_const()
        };
        let regular = !swapped && regular(data.cast::<T>(), len, stride);
        let layout = Layout {
            data,
            len,
            stride,
            swapped,
            regular,
        };
        Ok(Self {
            layout,
            _guard: Guard::Untyped(guard),
        })
    }

    /// The number of values.
    pub(crate) fn len(&self) -> usize {
        self.layout.len
    }

    /// The values, in the array's logical order, read where they are.
    pub(crate) fn values(&self) -> NumpyValues<'_, T> {
        let layout = self.layout;
        if !layout.regular {
            return NumpyValues::Strided(Strided {
                layout,
                next: 0,
                _input: std::marker::PhantomData,
            });
        }
        if layout.len == 0 {
            return NumpyValues::Regular(&[]); // no element: no pointer to vouch for
        }
        // SAFETY: admission saw a contiguous array of `len` aligned native `T` at
        // `data` (`regular`), borrowed for reading for as long as `self` lives.
        NumpyValues::Regular(unsafe {
            std::slice::from_raw_parts(layout.data.cast::<T>(), layout.len)
        })
    }

    /// The values as a contiguous native slice when aligned and tightly packed.
    #[allow(dead_code)]
    pub(crate) fn as_slice(&self) -> Option<&[T]> {
        match self.values() {
            NumpyValues::Regular(slice) => Some(slice),
            NumpyValues::Strided(_) => None,
        }
    }

    /// Element `i < len`, bounds-checked and byte-swapped when needed.
    #[inline]
    pub(crate) fn get(&self, i: usize) -> T {
        self.layout.at(i)
    }

    /// Iterate over every element in logical order.
    pub(crate) fn iter(&self) -> Strided<'_, T> {
        Strided {
            layout: self.layout,
            next: 0,
            _input: std::marker::PhantomData,
        }
    }

    /// The values mapped by `f` into one output, admitted first ([`numpy_values`]).
    pub(crate) fn map<U>(&self, what: &'static str, mut f: impl FnMut(T) -> U) -> PyResult<Vec<U>> {
        numpy_values(self.len(), what, |out| match self.values() {
            NumpyValues::Regular(values) => out.extend(values.iter().map(|&v| f(v))),
            NumpyValues::Strided(values) => values.extend_into(out, f),
        })
    }

    /// The values mapped by `f` into one output, admitted first ([`numpy_values`]); the
    /// first value `f` refuses ends the read with its error.
    pub(crate) fn try_map<U>(
        &self,
        what: &'static str,
        mut f: impl FnMut(T) -> PyResult<U>,
    ) -> PyResult<Vec<U>> {
        let mut out = Vec::new();
        out.try_reserve_exact(self.len())
            .map_err(|_| pyerr(volas_core::materialization::reservation_error(0, what)))?;
        match self.values() {
            NumpyValues::Regular(values) => {
                values.iter().try_for_each(|&v| f(v).map(|u| out.push(u)))?
            }
            NumpyValues::Strided(mut values) => {
                values.try_for_each(|v| f(v).map(|u| out.push(u)))?
            }
        }
        Ok(out)
    }

    /// The values as an owned vector: the one copy, admitted first.
    pub(crate) fn into_vec(self) -> PyResult<Vec<T>> {
        numpy_values(self.len(), "NumPy values", |out| match self.values() {
            NumpyValues::Regular(values) => out.extend_from_slice(values),
            NumpyValues::Strided(values) => values.extend_into(out, |v| v),
        })
    }
}

/// Whether Rust may see `len` elements at `data`, `stride` bytes apart, as a `[T]`:
/// an aligned start and one element per item size (any stride when there are fewer
/// than two elements). NumPy guarantees neither (a field of a packed record, a buffer
/// read at an odd offset), and a Rust reference to anything else is undefined behaviour.
fn regular<T>(data: *const T, len: usize, stride: isize) -> bool {
    (data as usize).is_multiple_of(std::mem::align_of::<T>())
        && (len < 2 || stride == std::mem::size_of::<T>() as isize)
}

/// The `len` values `fill` reads out of a NumPy array, admitted against the host's memory
/// and reserved fallibly first (`MemoryError` naming the bytes, [`volas_core::reserve_rows`]):
/// an array's length is no proof of memory — a zero-stride array declares any length.
fn numpy_values<T>(
    len: usize,
    what: &'static str,
    fill: impl FnOnce(&mut Vec<T>),
) -> PyResult<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| pyerr(volas_core::materialization::reservation_error(0, what)))?;
    fill(&mut out);
    Ok(out)
}

/// Guard that `(len - 1) * stride` fits in `isize` before any strided pointer
/// arithmetic is performed on a 1-D NumPy array.
pub(crate) fn check_stride_range(len: usize, stride: isize, source: &str) -> PyResult<()> {
    let last = isize::try_from(len.saturating_sub(1)).ok();
    if last.and_then(|last| last.checked_mul(stride)).is_none() {
        return Err(crate::errors::val_err(format!(
            "{source} stride exceeds the addressable range"
        )));
    }
    Ok(())
}

/// Active read-borrow guard for a 1-D NumPy array, acquiring `rust-numpy`'s
/// `try_readonly()` whenever the array has a native `Element` type.
#[allow(dead_code)] // RAII borrow guards held alive for the duration of strided reads
enum ReadGuard<'py> {
    F64(PyReadonlyArray1<'py, f64>),
    F32(PyReadonlyArray1<'py, f32>),
    I64(PyReadonlyArray1<'py, i64>),
    I32(PyReadonlyArray1<'py, i32>),
    Int16(PyReadonlyArray1<'py, i16>),
    Int8(PyReadonlyArray1<'py, i8>),
    U64(PyReadonlyArray1<'py, u64>),
    U32(PyReadonlyArray1<'py, u32>),
    U16(PyReadonlyArray1<'py, u16>),
    U8(PyReadonlyArray1<'py, u8>),
    Bool(PyReadonlyArray1<'py, bool>),
    /// Byte-swapped, `float16`, or `datetime64` arrays that have no native
    /// `rust-numpy::Element` impl; held alive for the duration of the read.
    Untyped(Bound<'py, PyUntypedArray>),
}

impl<'py> ReadGuard<'py> {
    fn acquire(array: &Bound<'py, PyUntypedArray>) -> PyResult<Self> {
        if let Ok(a) = array.cast::<PyArray1<f64>>() {
            return Ok(Self::F64(a.try_readonly()?));
        }
        if let Ok(a) = array.cast::<PyArray1<f32>>() {
            return Ok(Self::F32(a.try_readonly()?));
        }
        if let Ok(a) = array.cast::<PyArray1<i64>>() {
            return Ok(Self::I64(a.try_readonly()?));
        }
        if let Ok(a) = array.cast::<PyArray1<i32>>() {
            return Ok(Self::I32(a.try_readonly()?));
        }
        if let Ok(a) = array.cast::<PyArray1<i16>>() {
            return Ok(Self::Int16(a.try_readonly()?));
        }
        if let Ok(a) = array.cast::<PyArray1<i8>>() {
            return Ok(Self::Int8(a.try_readonly()?));
        }
        if let Ok(a) = array.cast::<PyArray1<u64>>() {
            return Ok(Self::U64(a.try_readonly()?));
        }
        if let Ok(a) = array.cast::<PyArray1<u32>>() {
            return Ok(Self::U32(a.try_readonly()?));
        }
        if let Ok(a) = array.cast::<PyArray1<u16>>() {
            return Ok(Self::U16(a.try_readonly()?));
        }
        if let Ok(a) = array.cast::<PyArray1<u8>>() {
            return Ok(Self::U8(a.try_readonly()?));
        }
        if let Ok(a) = array.cast::<PyArray1<bool>>() {
            return Ok(Self::Bool(a.try_readonly()?));
        }
        Ok(Self::Untyped(array.clone()))
    }
}

/// A 1-D NumPy array of `T` values — native, or in the other byte order — admitted
/// into Rust ([`NumpyInput`]); `None` for any other value. The array's dtype, shape,
/// start and strides are read from the array object itself, never through Python;
/// nothing is read or copied until the caller reads the values.
pub(crate) fn numpy_input<'py, T: Plain>(
    v: &Bound<'py, PyAny>,
) -> PyResult<Option<NumpyInput<'py, T>>> {
    if let Ok(array) = v.cast::<PyArray1<T>>() {
        let reading = array.try_readonly()?;
        let (data, len, stride) = (array.data().cast_const(), array.len(), array.strides()[0]);
        check_stride_range(len, stride, "NumPy array")?;
        let layout = Layout {
            data: data.cast::<u8>(),
            len,
            stride,
            swapped: false,
            regular: regular(data, len, stride),
        };
        return Ok(Some(NumpyInput {
            layout,
            _guard: Guard::Typed(reading),
        }));
    }
    let Ok(array) = v.cast::<PyUntypedArray>() else {
        return Ok(None);
    };
    if !T::swapped_layout(array) {
        return Ok(None);
    }
    NumpyInput::from_untyped(array, "NumPy array").map(Some)
}

/// A 1-D NumPy bool array's values (`None` for any other value), read **by value**: a
/// byte is true when it is not zero, as NumPy reads it. NumPy does not keep a bool
/// array's bytes to 0 / 1 (`np.array([2], np.uint8).view(bool)`), and a Rust `bool`
/// holding any other byte is undefined behaviour — so the buffer is never seen as
/// `&[bool]`: it is read as the bytes it is, at the array's own byte stride.
pub(crate) fn numpy_bools(v: &Bound<'_, PyAny>) -> PyResult<Option<Vec<bool>>> {
    let Ok(array) = v.cast::<PyArray1<bool>>() else {
        return Ok(None);
    };
    let bytes = NumpyInput::<u8>::from_untyped(array.as_untyped(), "NumPy array")?;
    bytes.map("NumPy values", |b| b != 0).map(Some)
}

/// Measure exact UTF-8 payload bytes and missingness for a readable 1-D NumPy
/// array cast to `str`, matching `volas_core::Column::cast(DType::Utf8)`.
pub(crate) fn numpy_text_price(
    v: &Bound<'_, PyAny>,
    mode: volas_core::FloatNaNMode,
) -> PyResult<Option<crate::frame_input::TextCastPrice>> {
    use std::fmt::Write;
    use crate::frame_input::TextCastPrice;

    struct Counter(u128);
    impl Write for Counter {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            self.0 = self.0.saturating_add(s.len() as u128);
            Ok(())
        }
    }

    fn measure<T: Plain>(
        v: &Bound<'_, PyAny>,
        mut add: impl FnMut(&mut Counter, &mut bool, T),
    ) -> PyResult<Option<TextCastPrice>> {
        let Some(input) = numpy_input::<T>(v)? else {
            return Ok(None);
        };
        let mut counter = Counter(0);
        let mut has_missing = false;
        match input.values() {
            NumpyValues::Regular(values) => {
                for &x in values {
                    add(&mut counter, &mut has_missing, x);
                }
            }
            NumpyValues::Strided(values) => {
                for x in values {
                    add(&mut counter, &mut has_missing, x);
                }
            }
        }
        Ok(Some(TextCastPrice {
            payload_bytes: counter.0,
            has_missing,
        }))
    }

    if let Some(price) = measure::<f64>(v, |c, m, x| {
        if mode.is_na(x) { *m = true; } else { let _ = write!(c, "{x}"); }
    })? {
        return Ok(Some(price));
    }
    if let Some(price) = measure::<f32>(v, |c, m, x| {
        if mode.is_na(x) { *m = true; } else { let _ = write!(c, "{x}"); }
    })? {
        return Ok(Some(price));
    }
    if let Some(price) = measure::<i64>(v, |c, _, x| { let _ = write!(c, "{x}"); })? {
        return Ok(Some(price));
    }
    if let Some(price) = measure::<i32>(v, |c, _, x| { let _ = write!(c, "{x}"); })? {
        return Ok(Some(price));
    }
    if let Some(price) = measure::<i16>(v, |c, _, x| { let _ = write!(c, "{x}"); })? {
        return Ok(Some(price));
    }
    if let Some(price) = measure::<i8>(v, |c, _, x| { let _ = write!(c, "{x}"); })? {
        return Ok(Some(price));
    }
    if let Some(price) = measure::<u32>(v, |c, _, x| { let _ = write!(c, "{x}"); })? {
        return Ok(Some(price));
    }
    if let Some(price) = measure::<u16>(v, |c, _, x| { let _ = write!(c, "{x}"); })? {
        return Ok(Some(price));
    }
    if let Some(price) = measure::<u8>(v, |c, _, x| { let _ = write!(c, "{x}"); })? {
        return Ok(Some(price));
    }
    if let Ok(array) = v.cast::<PyArray1<bool>>() {
        let bytes = NumpyInput::<u8>::from_untyped(array.as_untyped(), "NumPy array")?;
        let mut payload = 0u128;
        match bytes.values() {
            NumpyValues::Regular(values) => {
                for &b in values {
                    payload = payload.saturating_add(if b != 0 { 4 } else { 5 });
                }
            }
            NumpyValues::Strided(values) => {
                for b in values {
                    payload = payload.saturating_add(if b != 0 { 4 } else { 5 });
                }
            }
        }
        return Ok(Some(TextCastPrice { payload_bytes: payload, has_missing: false }));
    }
    Ok(None)
}
