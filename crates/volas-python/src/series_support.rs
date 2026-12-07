//! Free helpers backing the Series surface (arith / compare / logical
//! resolution, the typed-scalar fill, slicing, and small constructors).

use volas_core::ColumnView;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyInt, PySlice, PyString};
use volas_core::{
    fits, ArithOp, BinOp, BoolOp, CmpOp, Column, DType, Index, Operand, Series,
};

#[allow(unused_imports)]
use crate::*;

pub(crate) fn slice_series(s: &Series, slice: &Bound<'_, PySlice>) -> PyResult<PySeries> {
    let len = s.len();
    let info = slice_indices(slice, len)?;
    let positions = crate::frame_index::positional_slice(&info).positions()?;
    let index = Arc::new(s.index().take(&positions).map_err(pyerr)?);
    let data = s.data().take(&positions).map_err(pyerr)?;
    Ok(PySeries {
        inner: Series::new(s.name().map(str::to_owned), data, index).map_err(pyerr)?,
    })
}

/// The right-hand operand of a Series arithmetic op: a length-aligned column, or
/// one cell. A Series must share the index; a scalar is one cell of a *type-based* dtype
/// (Python `bool` / `np.bool_` -> bool, `np.int32` -> i32, `int` / other NumPy
/// ints -> i64, `np.float32` -> f32, `float` / other NumPy floats -> f64) so
/// `bool_series + True -> bool`, `int32_series + np.int32(1) -> int32`,
/// `float32_series + np.float32(1) -> float32`, `int_series + 2 -> int64` and
/// `+ 2.0 -> float64`, matching pandas / NumPy promotion. Anything else raises.
pub(crate) fn series_rhs(s: &Series, other: &Bound<'_, PyAny>) -> PyResult<Rhs> {
    if let Some(o) = borrowed::<PySeries>(other)? {
        require_aligned(s.index(), o.inner.index())?;
        return Ok(Rhs::Column(o.inner.data().clone()));
    }
    if let Some(values) = array_operand(s, other)? {
        return Ok(Rhs::Column(values));
    }
    Ok(Rhs::Cell(CellScalar::of(other)?.arithmetic_operand(s.data().dtype())?))
}

/// The right operand of a Series binary operator: a same-length column, or a
/// scalar's one typed cell that every row reads in place.
pub(crate) enum Rhs {
    Column(Column),
    Cell(Column),
}

impl Rhs {
    /// Apply `op` with `left` on the left, or on the right when `swap` (the
    /// reflected `__radd__` etc.).
    fn apply(&self, left: &Column, swap: bool, op: ArithOp) -> PyResult<Column> {
        match self {
            Rhs::Column(rhs) if swap => rhs.arith_in_budget(Operand::Column(left), op, &mut host()),
            Rhs::Column(rhs) => left.arith_in_budget(Operand::Column(rhs), op, &mut host()),
            Rhs::Cell(cell) => left.arith_in_budget(Operand::Cell { cell, reflected: swap }, op, &mut host()),
        }
        .map_err(pyerr)
    }
}

fn host() -> volas_core::MemoryBudget {
    volas_core::MemoryBudget::host_default()
}

/// An array operand of a Series binary operator (arithmetic, comparison, logic) — a
/// 1-D NumPy array, a list or a tuple — as a column: it has no labels, so it pairs
/// with the series by position and must have its length (a `ValueError` otherwise).
/// `None` for any other operand (a scalar, a 0-d array).
pub(crate) fn array_operand(s: &Series, other: &Bound<'_, PyAny>) -> PyResult<Option<Column>> {
    if !crate::array_like::is_array(other)? {
        return Ok(None);
    }
    let values = pyany_to_column(other)?;
    if values.len() != s.len() {
        return Err(PyValueError::new_err(format!(
            "operands have different lengths: a Series of {} and an array of {}",
            s.len(),
            values.len()
        )));
    }
    Ok(Some(values))
}

/// Guard a positional binary op between two labelled operands — the single
/// alignment rule, owned by [`Index::require_aligned`]. Same-frame columns share
/// the index allocation (pointer identity, O(1)); otherwise the labels are compared. A
/// mismatch is an error rather than a silently misaligned (positional) result —
/// volas does not auto-align by label.
pub(crate) fn require_aligned(a: &Index, b: &Index) -> PyResult<()> {
    if std::ptr::eq(a, b) {
        return Ok(());
    }
    a.require_aligned(b).map_err(pyerr)
}

/// Equality returns False for different labels, but a datetime awareness mismatch
/// is still an invalid comparison. Empty datetime slices preserve that metadata:
/// the alignment owner checks it without making a label mismatch an error here.
pub(crate) fn require_comparable_indexes(a: &Index, b: &Index) -> PyResult<()> {
    if !std::ptr::eq(a, b)
        && matches!((a.kind(), b.kind()), (volas_core::IndexKind::Datetime(..), volas_core::IndexKind::Datetime(..)))
    {
        a.slice(0, 0).require_aligned(&b.slice(0, 0)).map_err(pyerr)?;
    }
    Ok(())
}

pub(crate) fn indexes_equal(a: &Index, b: &Index) -> PyResult<bool> {
    require_comparable_indexes(a, b)?;
    Ok(std::ptr::eq(a, b) || a.label_eq(b))
}

/// A new `Series` carrying `s`'s name and index over an already-built column.
/// Used by the dtype-preserving transforms (the typed Column ops decide dtype).
pub(crate) fn col_to_series(s: &Series, data: Column) -> PyResult<PySeries> {
    Ok(PySeries {
        inner: Series::new(s.name().map(str::to_owned), data, Arc::clone(s.index())).map_err(pyerr)?,
    })
}

/// Run an operation computed in this crate under `op`'s plan for `col`, which
/// volas-core admits against the host before `kernel` allocates anything.
pub(crate) fn admit_op(
    col: &Column,
    op: volas_core::ColumnOp,
    kernel: impl FnOnce(&Column) -> PyResult<Column>,
) -> PyResult<Column> {
    col.admit_op(op, kernel).map_err(pyerr)?
}

/// The pandas `describe` row labels (the index of a describe result).
pub(crate) fn describe_labels() -> Vec<String> {
    ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
        .iter()
        .map(|s| s.to_string())
        .collect()
}

/// A new Bool `Series` carrying `s`'s name and index.
pub(crate) fn bool_series(s: &Series, out: Vec<bool>) -> PyResult<PySeries> {
    Ok(PySeries {
        inner: Series::new(s.name().map(str::to_owned), Column::bool(out), Arc::clone(s.index())).map_err(pyerr)?,
    })
}

/// A Series `+ - *` op against `other` (scalar / aligned Series), dtype-preserving
/// via the typed [`Column::binary`]. `swap` puts `other` on the left (the reflected
/// `__radd__` etc.). True division is separate ([`series_div`], always float).
pub(crate) fn series_arith(
    s: &Series,
    other: &Bound<'_, PyAny>,
    op: BinOp,
    swap: bool,
) -> PyResult<PySeries> {
    col_to_series(s, series_rhs(s, other)?.apply(s.data(), swap, ArithOp::Bin(op))?)
}

/// A Series `/` op (always float). `swap` reflects it (`__rtruediv__`).
pub(crate) fn series_div(s: &Series, other: &Bound<'_, PyAny>, swap: bool) -> PyResult<PySeries> {
    col_to_series(s, series_rhs(s, other)?.apply(s.data(), swap, ArithOp::Div)?)
}

/// A Series `//` op (floor division, dtype-preserving). `swap` reflects it
/// (`__rfloordiv__`).
pub(crate) fn series_floordiv(s: &Series, other: &Bound<'_, PyAny>, swap: bool) -> PyResult<PySeries> {
    col_to_series(s, series_rhs(s, other)?.apply(s.data(), swap, ArithOp::FloorDiv)?)
}

/// Element-wise comparison -> bool Series (positional), dtype-aware via
/// [`Column::compare`]: `str` / `datetime` / `bool` compare by native value (no f64
/// funnel), numeric exactly (no float64 round trip). A missing slot follows IEEE (`!=` true, else false).
/// The right operand is built to the left column's dtype (a str scalar for a str
/// column, a parsed timestamp for a datetime column, a number for a numeric one).
pub(crate) fn series_cmp(s: &Series, other: &Bound<'_, PyAny>, op: CmpOp) -> PyResult<PySeries> {
    let out = if let Some(o) = borrowed::<PySeries>(other)? {
        require_aligned(s.index(), o.inner.index())?;
        s.data().compare(o.inner.data(), op).map_err(pyerr)?
    } else if let Some(values) = array_operand(s, other)? {
        s.data().compare(&values, op).map_err(pyerr)?
    } else {
        CellScalar::of(other)?.compare_column(s.data(), op)?
    };
    col_to_series(s, out)
}

/// The non-NaN `f64` values of a column for the NaN-skipping float64 reduction
/// `op` (an int64 past 2^53 raises).
pub(crate) fn non_nan(col: &Column, op: &str) -> PyResult<Vec<f64>> {
    Ok(col.to_f64_domain(op).map_err(pyerr)?.into_iter().filter(|x| !x.is_nan()).collect())
}

/// The position of the first maximum (`want_max`) or minimum present value,
/// dtype-aware (numeric by value, str lexically, datetime by raw i64 — NOT the
/// f64 funnel, which loses sub-256ns datetime ordering); errors on an all-NA
/// column. Backs `Series.idxmax` / `idxmin`.
pub(crate) fn argext(col: &Column, want_max: bool) -> PyResult<usize> {
    col.arg_extreme(want_max)
        .ok_or_else(|| PyValueError::new_err("Encountered all NA values"))
}

/// A boolean mask / condition column as a `Vec<bool>`, rejecting any missing cell. A
/// missing condition is an *unknown* signal — silently reading it as `False`
/// would drop a row (filtering) or fill it in the `False` direction (`where` /
/// `mask`) exactly like a deliberate negative, which in a live system turns a
/// data gap into a trade signal. The user must fill or drop the NA first.
pub(crate) fn bool_mask_vec(col: &Column) -> PyResult<Vec<bool>> {
    let ColumnView::Bool(values, validity) = col.view() else {
        return Err(PyTypeError::new_err("boolean mask/condition must be a boolean column"));
    };
    if validity.has_nulls() {
        return Err(PyValueError::new_err(
            "boolean mask/condition contains volas.NA; an unknown signal is not \
             treated as False — fill or drop the NA before masking",
        ));
    }
    Ok(values.to_vec())
}

/// A recognized boolean-mask key's values. A NumPy bool array is read by value
/// ([`crate::numpy_input::numpy_bools`]): its bytes are never seen as Rust `bool`s.
pub(crate) struct BoolMask(Vec<bool>);

impl BoolMask {
    pub(crate) fn values(&self) -> std::borrow::Cow<'_, [bool]> {
        std::borrow::Cow::Borrowed(&self.0)
    }
}

/// Recognise a boolean-mask key (`s[mask]` / `df[mask] = v`): a boolean Series, a
/// boolean ndarray, or a non-empty `list[bool]`. A DataFrame is never a 1-D
/// selector. Other unrecognized keys fall through to label / position / column handling.
pub(crate) fn bool_mask_key<'a>(
    key: &Bound<'_, PyAny>,
    labels: impl FnOnce() -> PyResult<std::borrow::Cow<'a, Index>>,
) -> PyResult<Option<BoolMask>> {
    if key.is_instance_of::<PyString>() || key.is_instance_of::<PySlice>() {
        return Ok(None);
    }
    if let Some(r) = crate::array_like::rank(key)? {
        if r >= 2 {
            return Err(PyTypeError::new_err(format!(
                "a {r}-D {} is not a one-dimensional selector",
                key.get_type().name()?
            )));
        }
    }
    if let Some(s) = borrowed::<PySeries>(key)? {
        return Ok(match s.inner.data().view() {
            ColumnView::Bool(..) => {
                require_aligned(labels()?.as_ref(), s.inner.index())?;
                Some(BoolMask(bool_mask_vec(s.inner.data())?))
            },
            _ => None,
        });
    }
    if let Some(bits) = crate::numpy_input::numpy_bools(key)? {
        // MaskedArray is an ndarray subclass: its validity is read with its buffer.
        if let Some(col) = crate::coerce::masked_array_column(key)? {
            return Ok(Some(BoolMask(bool_mask_vec(&col)?)));
        }
        return Ok(Some(BoolMask(bits)));
    }
    match applies(crate::sequence::sequence_items::<bool>(key, "mask values"))? {
        Some(m) if !m.is_empty() => Ok(Some(BoolMask(m))),
        _ => Ok(None),
    }
}

/// The `other` argument of `where` / `mask` / `fillna`, read once before any cell
/// needs it: a missing value (the default `None`, `NaN`, `volas.NA`) is a dtype-
/// preserving NA fill, a Series contributes its own column (index-aligned), and any
/// other value must be a [`FillScalar`]. Reading it does not depend on the data, so a
/// value that is no fill — or a misaligned Series — raises even where every cell is
/// kept, and an error the value's own conversion raises propagates.
pub(crate) enum Fill<'a, 'py> {
    Na,
    Series(Column),
    Scalar(FillScalar<'a, 'py>),
}

impl<'a, 'py> Fill<'a, 'py> {
    pub(crate) fn of(other: Option<&'a Bound<'py, PyAny>>, s: &Series) -> PyResult<Self> {
        match other {
            None => Ok(Fill::Na),
            Some(o) => {
                if let Some(ser) = borrowed::<PySeries>(o)? {
                    require_aligned(s.index(), ser.inner.index())?;
                    return Ok(Fill::Series(ser.inner.data().clone()));
                }
                Ok(FillScalar::of_series(o)?.map_or(Fill::Na, Fill::Scalar))
            }
        }
    }

    /// Apply this fill to `col` wherever `keep[i]` is false, preserving or
    /// promoting `col`'s dtype. String scalar fills charge only replaced cells.
    pub(crate) fn apply(&self, col: &Column, keep: &[bool]) -> PyResult<Column> {
        let kd = col.dtype();
        match self {
            // the default fill is a dtype-preserving all-NA column (str -> NA str,
            // datetime -> NaT, int/bool -> their NA), so a str/datetime `where` keeps
            // its kept values instead of funneling them to NaN.
            Fill::Na => col.select(keep, &Column::na_of(kd, col.len()).map_err(pyerr)?, kd).map_err(pyerr),
            Fill::Series(other) => {
                let odt = other.dtype();
                let target = if kd == odt { kd } else { volas_core::binary_supertype(kd, odt) };
                col.select(keep, other, target).map_err(pyerr)
            }
            Fill::Scalar(scalar) => scalar.apply(col, keep),
        }
    }
}

#[derive(Clone, Copy)]
enum FillTarget {
    Series,
    Frame,
}

/// What a scalar fill is, decided by the value alone ([`FillScalar::of_series`] / [`FillScalar::of_frame`]).
enum FillKind<'py> {
    /// Text, read only by a str column it fills.
    Text,
    /// A `Timestamp`, `datetime` / `date` or `np.datetime64`, parsed for the datetime
    /// column it fills.
    Instant,
    Bool(bool),
    Int(i64),
    Float(f64),
    /// The exact float64 encoding of an integer outside int64.
    WideInt { integer: Bound<'py, PyInt>, exact: f64 },
}

/// A scalar fill: the shared typed-scalar rule of the Series and the (per-column)
/// DataFrame `where` / `mask` / `fillna` surfaces. The value is read once: a value of
/// none of the fill kinds is a `TypeError` whatever the data. Errors from the
/// value's numeric conversion protocols propagate. Per column ([`column`])
/// a str scalar fills a str column, an instant or a datetime string a datetime column,
/// a bool / number a numeric-family column; an incompatible scalar (a number into a
/// str or datetime column) is a `TypeError` — never a silent numeric -> non-numeric
/// coercion.
///
/// [`column`]: FillScalar::column
pub(crate) struct FillScalar<'a, 'py> {
    scalar: CellScalar<'a, 'py>,
    kind: FillKind<'py>,
    target: FillTarget,
}

impl<'a, 'py> FillScalar<'a, 'py> {
    pub(crate) fn of_series(value: &'a Bound<'py, PyAny>) -> PyResult<Option<Self>> {
        Self::admit(value, FillTarget::Series)
    }

    pub(crate) fn of_frame(value: &'a Bound<'py, PyAny>) -> PyResult<Option<Self>> {
        Self::admit(value, FillTarget::Frame)
    }

    fn admit(value: &'a Bound<'py, PyAny>, target: FillTarget) -> PyResult<Option<Self>> {
        let scalar = CellScalar::of(value)?;
        if scalar.is_missing_symbol() {
            return Ok(None);
        }
        let value = scalar.value();
        let invalid = || -> PyResult<PyErr> {
            let name = value.get_type().name()?;
            let expected = match target {
                FillTarget::Series => "a number, a bool, a string, an instant, volas.NA or a Series",
                FillTarget::Frame => "a number, a bool, a string, an instant or volas.NA",
            };
            Ok(PyTypeError::new_err(format!("fill must be {expected}, not {name}")))
        };
        if crate::array_like::is_array(value)? {
            return Err(invalid()?);
        }
        let kind = if scalar.is_text() {
            FillKind::Text
        } else if scalar.is_instant() {
            FillKind::Instant
        } else if let Some(b) = scalar.bool_value() {
            FillKind::Bool(b)
        } else if let Some(integer) = index_integer(value)? {
            if let Some(i) = applies(integer.extract::<i64>())? {
                FillKind::Int(i)
            } else {
                let exact = crate::cell_scalar::wide_integer_as_float(&integer, DType::F64)?;
                FillKind::WideInt { integer, exact }
            }
        } else if let Some(x) = crate::cell_scalar::float_operand(value)? {
            if x.is_nan() {
                return Ok(None);
            }
            FillKind::Float(x)
        } else {
            return Err(invalid()?);
        };
        Ok(Some(FillScalar { scalar, kind, target }))
    }

    /// The fill text, `None` for any other fill: read through the scalar, which unboxes
    /// it once, the first time a str column takes it, so a fill no str column takes is
    /// never copied.
    fn text(&self) -> PyResult<Option<std::borrow::Cow<'_, str>>> {
        self.scalar.text()?.map(|text| text.to_cow()).transpose()
    }

    fn not_numeric_err(&self) -> PyErr {
        PyTypeError::new_err(match self.target {
            FillTarget::Series => "fill must be a number, a matching-dtype scalar, or a Series",
            FillTarget::Frame => "fill must be a number or a matching-dtype scalar",
        })
    }

    /// Apply this scalar fill to `col` wherever `keep[i]` is false. A string
    /// scalar fills only the replaced slots directly (never broadcasting across
    /// kept cells) and admits total bytes before allocating.
    pub(crate) fn apply(&self, col: &Column, keep: &[bool]) -> PyResult<Column> {
        let kd = col.dtype();
        if kd == DType::Utf8 {
            if let Some(text) = self.text()? {
                return col.select_str_scalar(keep, &text).map_err(pyerr);
            }
        }
        let (other_col, odt) = self.non_text_column(kd, col.len())?;
        // a float column absorbs any fill; a same-dtype fill keeps that
        // dtype; a mixed numeric fill promotes by the supertype.
        let target = if kd.is_float() || kd == odt {
            kd
        } else {
            volas_core::binary_supertype(kd, odt)
        };
        col.select(keep, &other_col, target).map_err(pyerr)
    }

    /// Validate that this scalar can fill `dtype` and return the resulting
    /// target dtype when applied to a column of `dtype`.
    pub(crate) fn target_dtype(&self, dtype: DType) -> PyResult<DType> {
        let odt = match (dtype, &self.kind) {
            (DType::Utf8, FillKind::Text) => return Ok(DType::Utf8),
            (DType::Utf8, _) => return Err(PyTypeError::new_err("fill for a str column must be a string")),
            (DType::Datetime, _) => {
                self.scalar.datetime_candidate().ok_or_else(|| PyTypeError::new_err(
                    "fill for a datetime column must be a Timestamp, a datetime or a datetime string, not a number",
                ))??;
                return Ok(DType::Datetime);
            }
            (_, FillKind::Text | FillKind::Instant) => return Err(self.not_numeric_err()),
            (DType::Bool, FillKind::Bool(_)) => return Ok(DType::Bool),
            (DType::Bool, FillKind::Int(i)) if *i == 0 || *i == 1 => return Ok(DType::Bool),
            (DType::Bool, FillKind::Float(x)) if *x == 0.0 || *x == 1.0 => return Ok(DType::Bool),
            (DType::Bool, _) => return Err(PyTypeError::new_err("fill for a bool column must be a bool (or 0/1)")),
            (_, FillKind::Bool(_)) => DType::Bool,
            (_, FillKind::Int(i)) => if dtype == DType::I32 && i32::try_from(*i).is_ok() { DType::I32 } else { DType::I64 },
            (DType::F32, FillKind::WideInt { .. }) => return Ok(DType::F32),
            (_, FillKind::WideInt { .. }) => DType::F64,
            (_, FillKind::Float(x)) => match dtype {
                DType::I32 if fits(DType::I32, *x) => DType::I32,
                _ if fits(DType::I64, *x) => DType::I64,
                _ => DType::F64,
            },
        };
        Ok(if dtype.is_float() || dtype == odt { dtype } else { volas_core::binary_supertype(dtype, odt) })
    }

    /// Broadcast a non-(Utf8, Text) scalar fill to `n` rows for a `dtype` column,
    /// plus the dtype it contributes.
    fn non_text_column(&self, dtype: DType, n: usize) -> PyResult<(Column, DType)> {
        match (dtype, &self.kind) {
            (DType::Utf8, _) => Err(PyTypeError::new_err("fill for a str column must be a string")),
            (DType::Datetime, _) => {
                let instant = self.scalar.datetime_candidate().ok_or_else(|| PyTypeError::new_err(
                    "fill for a datetime column must be a Timestamp, a datetime or a datetime string, not a number",
                ))??;
                Ok((Column::datetime(vec![instant; n]), DType::Datetime))
            }
            (_, FillKind::Text | FillKind::Instant) => Err(self.not_numeric_err()),
            // a bool column stays bool — a bool or 0/1 fills it; any
            // other number is an error, never a silent promotion to float.
            (DType::Bool, FillKind::Bool(b)) => Ok((Column::bool(vec![*b; n]), DType::Bool)),
            (DType::Bool, FillKind::Int(i)) if *i == 0 || *i == 1 => Ok((Column::bool(vec![*i == 1; n]), DType::Bool)),
            (DType::Bool, FillKind::Float(x)) if *x == 0.0 || *x == 1.0 => Ok((Column::bool(vec![*x != 0.0; n]), DType::Bool)),
            (DType::Bool, _) => Err(PyTypeError::new_err("fill for a bool column must be a bool (or 0/1)")),
            // a numeric column with a bool fill contributes bool (value-based promotion).
            (_, FillKind::Bool(b)) => Ok((Column::bool(vec![*b; n]), DType::Bool)),
            // an integer fill is carried as int64, exactly (never via
            // float64, so 2**53 + 1 stays itself); the select converts it losslessly.
            // it contributes the narrowest int width that fits, so an i32 column
            // filled with an integer stays int32, not widened to int64.
            (_, FillKind::Int(i)) => {
                let dt = if dtype == DType::I32 && i32::try_from(*i).is_ok() { DType::I32 } else { DType::I64 };
                Ok((Column::i64(vec![*i; n]), dt))
            }
            (DType::F32, FillKind::WideInt { integer, exact }) => {
                let narrow = *exact as f32;
                if narrow as f64 != *exact {
                    return Err(PyTypeError::new_err(format!(
                        "{integer} is not exactly representable as float32"
                    )));
                }
                Ok((Column::f32(vec![narrow; n]), DType::F32))
            }
            (_, FillKind::WideInt { exact, .. }) => Ok((Column::f64(vec![*exact; n]), DType::F64)),
            (_, FillKind::Float(x)) => {
                let dt = match dtype {
                    DType::I32 if fits(DType::I32, *x) => DType::I32,
                    _ if fits(DType::I64, *x) => DType::I64,
                    _ => DType::F64,
                };
                Ok((Column::f64(vec![*x; n]), dt))
            }
        }
    }
}

/// Exact output bytes for selecting `col` with a per-row predicate `keep_at(i)`
/// and optional scalar `fill` (or NA when `fill` is `None`), without allocating.
pub(crate) fn select_output_bytes(
    col: &Column,
    fill: Option<&FillScalar<'_, '_>>,
    mut keep_at: impl FnMut(usize) -> bool,
) -> PyResult<u128> {
    let n = col.len();
    let target = match fill {
        Some(f) => f.target_dtype(col.dtype())?,
        None => col.dtype(),
    };
    if let ColumnView::Str(buf, validity) = col.view() {
        let fill_bytes = match fill {
            Some(fill) => fill.text()?.map_or(0, |text| text.len() as u128),
            None => 0,
        };
        let (off, _) = buf.buffers();
        let off = off.as_slice();
        let mut payload = 0u128;
        let mut replaced = 0u128;
        for i in 0..n {
            if keep_at(i) {
                if validity.is_valid(i) {
                    payload = payload.saturating_add((off[i + 1] - off[i]) as u128);
                }
            } else {
                replaced += 1;
            }
        }
        payload = payload.saturating_add(replaced.saturating_mul(fill_bytes));
        return Ok(volas_core::BufferKind::StrColumn {
            rows: n,
            spare_rows: 0,
            payload_bytes: payload,
            spare_bytes: 0,
            validity: if validity.has_nulls() || fill.is_none() {
                volas_core::ValiditySpec::Bitmap { rows: n }
            } else {
                volas_core::ValiditySpec::None
            },
        }
        .bytes());
    }
    let nullable = matches!(target, DType::I64 | DType::I32 | DType::Bool);
    Ok(volas_core::BufferKind::FixedColumn {
        dtype: target,
        rows: n,
        spare: 0,
        validity: if nullable && (col.has_missing() || fill.is_none()) {
            volas_core::ValiditySpec::Bitmap { rows: n }
        } else {
            volas_core::ValiditySpec::None
        },
    }
    .bytes())
}

/// Element-wise boolean logic -> bool Series (both operands coerced to bool).
pub(crate) fn series_logical(s: &Series, other: &Bound<'_, PyAny>, op: BoolOp) -> PyResult<PySeries> {
    let (rhs, cell) = if let Some(o) = borrowed::<PySeries>(other)? {
        require_aligned(s.index(), o.inner.index())?;
        (o.inner.data().clone(), false)
    } else if let Some(values) = array_operand(s, other)? {
        (values, false)
    } else {
        let scalar = CellScalar::of(other)?;
        let truth = if scalar.is_na()? {
            scalar.require_missing_operand_dtype(s.data().dtype())?;
            // A missing scalar supplies the unknown truth value in Kleene logic.
            None
        } else if let Some(b) = scalar.bool_value() {
            Some(b)
        } else {
            let unsupported = || PyTypeError::new_err("unsupported operand for a Series logical op");
            let value = scalar.numeric_operand()?.ok_or_else(unsupported)?;
            if let Some(integer) = crate::convert::index_integer(value)? {
                Some(integer.is_truthy()?)
            } else if let Some(x) = crate::cell_scalar::float_operand(value)? {
                Some(x != 0.0)
            } else {
                return Err(unsupported());
            }
        };
        (Column::bool_from_options([truth]), true)
    };
    let operand = if cell { Operand::Cell { cell: &rhs, reflected: false } } else { Operand::Column(&rhs) };
    // Kleene three-valued logic, propagating volas.NA.
    col_to_series(s, s.data().logical(operand, op).map_err(pyerr)?)
}
