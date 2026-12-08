//! NumPy arrays read into Rust where NumPy says their elements are — the one way NumPy
//! data reaches Rust in this crate: an array's own buffer as a `[T]` when it is one,
//! otherwise element by element at its byte strides and in its byte order, straight
//! into the one output its caller admits.

use numpy::{Element, PyArray1, PyArrayDescr, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray1, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;

use volas_core::{text_cast_price, FloatNaNMode, TextCastCell, TextCastPrice};

use crate::array_like::NumpyKind;
use crate::pyerr;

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
    dtype.byteorder() == if cfg!(target_endian = "little") { b'>' } else { b'<' }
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
/// Rust in this crate ([`numpy_input`]). Its values are read **where NumPy says they
/// are** — the array's own buffer as a `[T]` when it is one (contiguous, aligned,
/// native order), otherwise element by element at the array's byte strides and in its
/// byte order ([`Strided`]) — straight into whatever the caller builds from them: no
/// intermediate copy is ever made, so the one output the caller admits is all that
/// is live. No Python method of the array (a subclass may override `copy`, `astype`,
/// `view`, `__array__` …) takes part.
pub(crate) struct NumpyInput<'py, T: Plain> {
    layout: Layout,
    /// An array of native `T`, borrowed for reading while its values are read.
    _reading: Option<PyReadonlyArray1<'py, T>>,
    /// An array in the other byte order, held while its values are read.
    _swapped: Option<Bound<'py, PyUntypedArray>>,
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
        let Layout { data, len, stride, swapped, .. } = self.layout;
        debug_assert!(i < len);
        // SAFETY: element `i < len` lies inside the live array [`numpy_input`] admitted
        // and holds while this borrow of it lives; every bit pattern is a `T` (`Plain`),
        // read without assuming alignment.
        let value = unsafe { data.offset(i as isize * stride).cast::<T>().read_unaligned() };
        if swapped { value.swapped() } else { value }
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

impl<T: Plain> NumpyInput<'_, T> {
    /// The number of values.
    pub(crate) fn len(&self) -> usize {
        self.layout.len
    }

    /// The values, in the array's logical order, read where they are.
    pub(crate) fn values(&self) -> NumpyValues<'_, T> {
        let layout = self.layout;
        if !layout.regular {
            return NumpyValues::Strided(Strided { layout, next: 0, _input: std::marker::PhantomData });
        }
        if layout.len == 0 {
            return NumpyValues::Regular(&[]); // no element: no pointer to vouch for
        }
        // SAFETY: admission saw a contiguous array of `len` aligned native `T` at
        // `data` (`regular`), borrowed for reading for as long as `self` lives.
        NumpyValues::Regular(unsafe { std::slice::from_raw_parts(layout.data.cast::<T>(), layout.len) })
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
    pub(crate) fn try_map<U>(&self, what: &'static str, mut f: impl FnMut(T) -> PyResult<U>) -> PyResult<Vec<U>> {
        let mut out = volas_core::reserve_rows(self.len(), what).map_err(pyerr)?;
        match self.values() {
            NumpyValues::Regular(values) => values.iter().try_for_each(|&v| f(v).map(|u| out.push(u)))?,
            NumpyValues::Strided(mut values) => values.try_for_each(|v| f(v).map(|u| out.push(u)))?,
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
    (data as usize).is_multiple_of(std::mem::align_of::<T>()) && (len < 2 || stride == std::mem::size_of::<T>() as isize)
}

/// The `len` values `fill` reads out of a NumPy array, admitted against the host's memory
/// and reserved fallibly first (`MemoryError` naming the bytes, [`volas_core::reserve_rows`]):
/// an array's length is no proof of memory — a zero-stride array declares any length.
fn numpy_values<T>(len: usize, what: &'static str, fill: impl FnOnce(&mut Vec<T>)) -> PyResult<Vec<T>> {
    let mut out = volas_core::reserve_rows(len, what).map_err(pyerr)?;
    fill(&mut out);
    Ok(out)
}

/// A 1-D NumPy array of `T` values — native, or in the other byte order — admitted
/// into Rust ([`NumpyInput`]); `None` for any other value. The array's dtype, shape,
/// start and strides are read from the array object itself, never through Python;
/// nothing is read or copied until the caller reads the values.
pub(crate) fn numpy_input<'py, T: Plain>(v: &Bound<'py, PyAny>) -> PyResult<Option<NumpyInput<'py, T>>> {
    if let Ok(array) = v.cast::<PyArray1<T>>() {
        let reading = array.try_readonly()?;
        let (data, len, stride) = (array.data().cast_const(), array.len(), array.strides()[0]);
        let layout = Layout { data: data.cast::<u8>(), len, stride, swapped: false, regular: regular(data, len, stride) };
        return Ok(Some(NumpyInput { layout, _reading: Some(reading), _swapped: None }));
    }
    let Ok(array) = v.cast::<PyUntypedArray>() else { return Ok(None) };
    if !T::swapped_layout(array) {
        return Ok(None);
    }
    // SAFETY: the data pointer of a live NumPy array object, held while its values are
    // read; its own description says `len` items of the size of `T` lie `stride` bytes
    // apart from it, and nothing runs Python (or writes the array) while they are read.
    let data = unsafe { (*array.as_array_ptr()).fields.data.cast::<u8>().cast_const() };
    let layout = Layout { data, len: array.len(), stride: array.strides()[0], swapped: true, regular: false };
    Ok(Some(NumpyInput { layout, _reading: None, _swapped: Some(array.clone()) }))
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
    let layout = Layout { data, len, stride, swapped: false, regular: regular(data, len, stride) };
    // the bytes as they are (a byte holds any bit pattern, a Rust `bool` does not),
    // borrowed for reading while `_reading` lives
    let bytes = NumpyInput::<u8> { layout, _reading: None, _swapped: None };
    bytes.map("NumPy values", |b| b != 0).map(Some)
}

/// The exact text a cast to `str` writes for the values of a 1-D NumPy array of a fixed
/// width volas reads in place ([`volas_core::text_cast_price`], the formatter the cast
/// writes with), read where they are and holding none of the text; `None` for values
/// read otherwise (a datetime's unit, an unsigned past int64, a float NumPy holds at
/// another width), which keep the cast's upper bound.
pub(crate) fn numpy_text_price(v: &Bound<'_, PyAny>, mode: FloatNaNMode) -> PyResult<Option<TextCastPrice>> {
    fn read<T: Plain>(v: &Bound<'_, PyAny>, cell: impl Fn(T) -> TextCastCell) -> PyResult<Option<TextCastPrice>> {
        Ok(numpy_input::<T>(v)?.map(|input| match input.values() {
            NumpyValues::Regular(values) => text_cast_price(values.iter().map(|&x| cell(x))),
            NumpyValues::Strided(values) => text_cast_price(values.map(cell)),
        }))
    }
    if let Some(price) = read::<f64>(v, |x| {
        if mode.is_na(x) { TextCastCell::Missing } else { TextCastCell::F64(x) }
    })? {
        return Ok(Some(price));
    }
    if let Some(price) = read::<f32>(v, |x| {
        if mode.is_na(x) { TextCastCell::Missing } else { TextCastCell::F32(x) }
    })? {
        return Ok(Some(price));
    }
    type Reader = fn(&Bound<'_, PyAny>) -> PyResult<Option<TextCastPrice>>;
    let readers: [Reader; 7] = [
        |v| read::<i64>(v, TextCastCell::I64),
        |v| read::<i32>(v, TextCastCell::I32),
        |v| read::<i16>(v, |x| TextCastCell::I64(x.into())),
        |v| read::<i8>(v, |x| TextCastCell::I64(x.into())),
        |v| read::<u32>(v, |x| TextCastCell::I64(x.into())),
        |v| read::<u16>(v, |x| TextCastCell::I64(x.into())),
        |v| read::<u8>(v, |x| TextCastCell::I64(x.into())),
    ];
    for reader in readers {
        if let Some(price) = reader(v)? {
            return Ok(Some(price));
        }
    }
    // a bool array is read by byte value, as its column reads it ([`numpy_bools`])
    let Ok(array) = v.cast::<PyArray1<bool>>() else { return Ok(None) };
    let _reading = array.try_readonly()?;
    let (data, len, stride) = (array.data().cast::<u8>().cast_const(), array.len(), array.strides()[0]);
    let layout = Layout { data, len, stride, swapped: false, regular: regular(data, len, stride) };
    let bytes = NumpyInput::<u8> { layout, _reading: None, _swapped: None };
    Ok(Some(match bytes.values() {
        NumpyValues::Regular(values) => text_cast_price(values.iter().map(|&b| TextCastCell::Bool(b != 0))),
        NumpyValues::Strided(values) => text_cast_price(values.map(|b| TextCastCell::Bool(b != 0))),
    }))
}
