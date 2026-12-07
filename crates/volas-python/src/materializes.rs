//! What a 1-D column input materializes to, decided from what it declares before any
//! value is read — the one owner of "which volas dtype will this input be".
//!
//! A frame plan's dtype ([`crate::frame_input::ColumnBudget`]), the refusals a frame
//! makes from dtypes alone before it reads any column, and the readers in
//! [`crate::coerce`] and [`crate::masked_array`] all take the dtype from here, so a
//! refusal made from a plan is the refusal its read would make, and a cast accepted on
//! construction (`DataFrame(data, dtype=...)`) is the cast `astype` accepts afterwards.

use pyo3::prelude::*;
use volas_core::DType;

use crate::coerce::{binary_numpy_dtype_error, no_complex_dtype, no_timedelta_dtype};

/// What a column input materializes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Materializes {
    /// A column of this dtype.
    To(DType),
    /// A column whose dtype is decided while it is read: by its values (an `object`
    /// array, a list), or by the format an import reads.
    Undecided,
    /// No column: what the input holds has no volas dtype.
    Refused(NoDType),
}

/// A NumPy dtype kind no volas dtype holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoDType {
    Complex,
    Timedelta,
    /// Byte strings and void records, named with the reader's context (`"masked "`).
    Binary(&'static str),
}

impl NoDType {
    pub(crate) fn error(self) -> PyErr {
        match self {
            Self::Complex => no_complex_dtype(),
            Self::Timedelta => no_timedelta_dtype(),
            Self::Binary(context) => binary_numpy_dtype_error(context),
        }
    }
}

impl Materializes {
    /// A 1-D NumPy array of dtype `(kind, itemsize)`, read as NumPy holds it: float32
    /// and int32 keep their width, every other integer (signed or unsigned) reads as
    /// int64 and every other float as float64.
    pub(crate) fn numpy(kind: u8, itemsize: usize) -> Self {
        match (kind, itemsize) {
            (b'c', _) => Self::Refused(NoDType::Complex),
            (b'm', _) => Self::Refused(NoDType::Timedelta),
            (b'S' | b'V', _) => Self::Refused(NoDType::Binary("")),
            (b'f', 4) => Self::To(DType::F32),
            (b'f', _) => Self::To(DType::F64),
            (b'i', 4) => Self::To(DType::I32),
            (b'i' | b'u', _) => Self::To(DType::I64),
            (b'b', _) => Self::To(DType::Bool),
            (b'M', _) => Self::To(DType::Datetime),
            (b'U' | b'T', _) => Self::To(DType::Utf8),
            // `object` (and any kind NumPy adds): its values decide
            _ => Self::Undecided,
        }
    }

    /// A NumPy masked array of dtype `(kind, itemsize)`: its data read as NumPy holds
    /// it ([`Self::numpy`]), a refusal naming the array as masked.
    pub(crate) fn masked(kind: u8, itemsize: usize) -> Self {
        match Self::numpy(kind, itemsize) {
            Self::Refused(NoDType::Binary(_)) => Self::Refused(NoDType::Binary("masked ")),
            read => read,
        }
    }

    /// A 1-D array-like that is not a NumPy array (a pandas `Series` or `Index` of a
    /// NumPy dtype, another object declaring a NumPy `dtype`), when its dtype decides
    /// the read: a datetime64 one reads its instants, an unsigned one widens to int64,
    /// an `object` one reads by its values, and an integer, float, bool or text one is
    /// read item by item as int64, float64, bool or str — float64 when it declares no
    /// item, as an empty list reads. `None` for an object whose dtype decides nothing
    /// (no one-character kind, no `itemsize`, a rank other than 1, or a kind read as a
    /// plain sequence).
    pub(crate) fn array_like(v: &Bound<'_, PyAny>) -> PyResult<Option<Self>> {
        if crate::array_like::rank(v)?.is_some_and(|rank| rank != 1) {
            return Ok(None);
        }
        let Some(kind) = crate::array_like::dtype_kind(v)? else { return Ok(None) };
        if kind == b'M' {
            return Ok(Some(Self::To(DType::Datetime)));
        }
        if v.getattr("dtype")?.getattr_opt("itemsize")?.is_none() {
            return Ok(None);
        }
        let by_items = |dtype: DType| -> PyResult<Option<Self>> {
            let empty = crate::sequence::declared_cells(v)? == Some(0);
            Ok(Some(Self::To(if empty { DType::F64 } else { dtype })))
        };
        match kind {
            b'c' => Ok(Some(Self::Refused(NoDType::Complex))),
            b'm' => Ok(Some(Self::Refused(NoDType::Timedelta))),
            b'u' => Ok(Some(Self::To(DType::I64))),
            b'O' => Ok(Some(Self::Undecided)),
            b'i' => by_items(DType::I64),
            b'f' => by_items(DType::F64),
            b'b' => by_items(DType::Bool),
            b'U' | b'T' => by_items(DType::Utf8),
            _ => Ok(None),
        }
    }

    /// A Python `range` of `len` integers: int64, float64 when empty (as an empty list
    /// reads).
    pub(crate) fn range(len: usize) -> Self {
        Self::To(if len == 0 { DType::F64 } else { DType::I64 })
    }

    /// The dtype decided before reading, if any.
    pub(crate) fn dtype(self) -> Option<DType> {
        match self {
            Self::To(dtype) => Some(dtype),
            Self::Undecided | Self::Refused(_) => None,
        }
    }

    /// Raise the refusal, if the input has no volas dtype.
    pub(crate) fn refuse(self) -> PyResult<()> {
        match self {
            Self::Refused(no) => Err(no.error()),
            Self::To(_) | Self::Undecided => Ok(()),
        }
    }

    /// Bytes the materialized column of `len` values retains, read from items of
    /// `itemsize` bytes: 4 or 8 per value at a fixed width, 1 per bool, the offsets and
    /// at most `itemsize` bytes of text per value for a NumPy text array, 1 per value
    /// (a lower bound) when the values decide, nothing for a refusal.
    pub(crate) fn retained_bytes(self, itemsize: usize, len: usize) -> u128 {
        let n = len as u128;
        match self {
            Self::To(DType::F32 | DType::I32) => n.saturating_mul(4),
            Self::To(DType::F64 | DType::I64 | DType::Datetime) => n.saturating_mul(8),
            Self::To(DType::Utf8) => n
                .saturating_add(1)
                .saturating_mul(8)
                .saturating_add(n.saturating_mul(itemsize as u128)),
            Self::To(DType::Bool) | Self::Undecided => n,
            Self::Refused(_) => 0,
        }
    }
}
