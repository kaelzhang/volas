//! Free helpers backing the Series surface (arith / compare / logical
//! resolution, the typed-scalar fill, slicing, and small constructors).

use volas_core::ColumnView;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PySlice, PyString};
use volas_core::{
    fits, BinOp, BoolOp, CmpOp, Column, DType, Index, Series,
};

#[allow(unused_imports)]
use crate::*;

pub(crate) fn slice_series(s: &Series, slice: &Bound<'_, PySlice>) -> PyResult<PySeries> {
    let len = s.len();
    let info = slice_indices(slice, len)?;
    let (start, stop, step) = (info.start, info.stop, info.step);
    let positions = strided(start, stop, step);
    let index = Arc::new(s.index().take(&positions).map_err(pyerr)?);
    let data = s.data().take(&positions);
    Ok(PySeries {
        inner: Series::new(s.name().map(str::to_owned), data, index).map_err(pyerr)?,
    })
}

/// The RHS of a Series binary op as an `f64` vector — another Series (aligned by
/// position) or a broadcast scalar. Two Series must share an index (see
/// [`require_aligned`]); volas never silently aligns by label.
/// The right-hand operand of a Series arithmetic op as a length-aligned column.
/// A Series must share the index; a scalar broadcasts with a *type-based* dtype
/// (Python `int`/`bool` -> i64, `float` -> f64) so `int_series + 2 -> int64` but
/// `+ 2.0 -> float64`, matching pandas. Anything else is unsupported.
pub(crate) fn series_rhs_col(s: &Series, other: &Bound<'_, PyAny>) -> PyResult<Column> {
    if let Ok(o) = other.extract::<PyRef<PySeries>>() {
        require_aligned(s.index(), o.inner.index())?;
        Ok(o.inner.data().clone())
    } else if let Some(values) = array_operand(s, other)? {
        Ok(values)
    } else if is_missing_symbol(other)? {
        // an NA scalar operand (a masked NumPy scalar included: never its hidden
        // value) poisons the whole result (known op unknown = unknown),
        // dtype-preserved — consistent with column-NA propagation and with
        // accepting np.nan. Broadcast an all-NA column of the series' dtype.
        Ok(Column::na_of(s.data().dtype(), s.len()))
    } else if let Some(b) = applies(other.extract::<bool>())? {
        Ok(Column::i64(vec![b as i64; s.len()]))
    } else if let Some(i) = applies(other.extract::<i64>())? {
        Ok(Column::i64(vec![i; s.len()]))
    } else if let Some(x) = applies(other.extract::<f64>())? {
        if other.is_exact_instance_of::<pyo3::types::PyFloat>() {
            return Ok(Column::f64(vec![x; s.len()]));
        }
        // an integer past int64 that float64 holds exactly (else a TypeError:
        // arithmetic on a rounded operand would be silently wrong), as a comparison
        Ok(broadcast(&scalar_to_column(other, DType::F64)?, s.len()))
    } else {
        Err(PyTypeError::new_err(
            "unsupported operand for a Series operation",
        ))
    }
}

/// An array operand of a Series binary operator (arithmetic, comparison, logic) — a
/// 1-D NumPy array, a list or a tuple — as a column: it has no labels, so it pairs
/// with the series by position and must have its length (a `ValueError` otherwise).
/// `None` for any other operand (a scalar, a 0-d array).
pub(crate) fn array_operand(s: &Series, other: &Bound<'_, PyAny>) -> PyResult<Option<Column>> {
    if !crate::frame_index::is_array(other) {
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

/// A new F64 `Series` carrying `s`'s name and index.
pub(crate) fn f64_series(s: &Series, out: Vec<f64>) -> PyResult<PySeries> {
    Ok(PySeries {
        inner: Series::new(s.name().map(str::to_owned), Column::f64(out), Arc::clone(s.index())).map_err(pyerr)?,
    })
}

/// A new `Series` carrying `s`'s name and index over an already-built column.
/// Used by the dtype-preserving transforms (the typed Column ops decide dtype).
pub(crate) fn col_to_series(s: &Series, data: Column) -> PyResult<PySeries> {
    Ok(PySeries {
        inner: Series::new(s.name().map(str::to_owned), data, Arc::clone(s.index())).map_err(pyerr)?,
    })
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
    let rhs = series_rhs_col(s, other)?;
    let (lhs, rhs) = if swap { (&rhs, s.data()) } else { (s.data(), &rhs) };
    col_to_series(s, lhs.binary(rhs, op).map_err(pyerr)?)
}

/// A Series `/` op (always float). `swap` reflects it (`__rtruediv__`).
pub(crate) fn series_div(s: &Series, other: &Bound<'_, PyAny>, swap: bool) -> PyResult<PySeries> {
    let rhs = series_rhs_col(s, other)?;
    let (lhs, rhs) = if swap { (&rhs, s.data()) } else { (s.data(), &rhs) };
    col_to_series(s, lhs.div(rhs).map_err(pyerr)?)
}

/// A Series `//` op (floor division, dtype-preserving). `swap` reflects it
/// (`__rfloordiv__`).
pub(crate) fn series_floordiv(s: &Series, other: &Bound<'_, PyAny>, swap: bool) -> PyResult<PySeries> {
    let rhs = series_rhs_col(s, other)?;
    let (lhs, rhs) = if swap { (&rhs, s.data()) } else { (s.data(), &rhs) };
    col_to_series(s, lhs.floordiv(rhs).map_err(pyerr)?)
}

/// Element-wise comparison -> bool Series (positional), dtype-aware via
/// [`Column::compare`]: `str` / `datetime` / `bool` compare by native value (no f64
/// funnel), numeric exactly (no float64 round trip). A missing slot follows IEEE (`!=` true, else false).
/// The right operand is built to the left column's dtype (a str scalar for a str
/// column, a parsed timestamp for a datetime column, a number for a numeric one).
pub(crate) fn series_cmp(s: &Series, other: &Bound<'_, PyAny>, op: CmpOp) -> PyResult<PySeries> {
    let rhs = compare_rhs_col(s, other)?;
    col_to_series(s, s.data().compare(&rhs, op).map_err(pyerr)?)
}

/// Build the right operand of a comparison as a column matching the left column's
/// dtype: a `Series` contributes its own column (index-aligned); a scalar is
/// broadcast and typed by the left dtype.
pub(crate) fn compare_rhs_col(s: &Series, other: &Bound<'_, PyAny>) -> PyResult<Column> {
    if let Ok(o) = other.extract::<PyRef<PySeries>>() {
        require_aligned(s.index(), o.inner.index())?;
        return Ok(o.inner.data().clone());
    }
    if let Some(values) = array_operand(s, other)? {
        return Ok(values);
    }
    cmp_scalar_col(other, s.data().dtype(), s.len())
}

/// Broadcast a comparison scalar to `n` rows, typed for a `dtype` column: a `str`
/// scalar for a `Str` column, a parsed timestamp for a `Datetime` column,
/// otherwise a bool / int / float column. A scalar that cannot match the dtype is
/// a `TypeError` (rather than a silent all-`False` mask).
pub(crate) fn cmp_scalar_col(v: &Bound<'_, PyAny>, dtype: DType, n: usize) -> PyResult<Column> {
    if is_missing_symbol(v)? {
        // no value to compare with (a masked NumPy scalar's hidden one included)
        return Err(PyTypeError::new_err(
            "cannot compare with a missing value (None, volas.NA or a masked scalar); test cells with isna()",
        ));
    }
    match dtype {
        DType::Utf8 => {
            let s = v.extract::<String>().map_err(|_| {
                PyTypeError::new_err("cannot compare a str column with a non-string scalar")
            })?;
            Ok(Column::str(vec![s; n]))
        }
        DType::Datetime => Ok(Column::datetime(vec![parse_ts(v)?; n])),
        _ => {
            if let Some(b) = applies(v.extract::<bool>())? {
                Ok(Column::bool(vec![b; n]))
            } else if let Some(i) = applies(v.extract::<i64>())? {
                Ok(Column::i64(vec![i; n]))
            } else if applies(v.extract::<f64>())?.is_some() {
                // a float, or an integer past int64 that float64 holds exactly (else a
                // TypeError: comparing against a rounded value would be silently wrong)
                Ok(broadcast(&scalar_to_column(v, DType::F64)?, n))
            } else {
                Err(PyTypeError::new_err("unsupported operand for a comparison"))
            }
        }
    }
}

/// The non-NaN `f64` values of a column for the NaN-skipping float64 reduction
/// `op` (an int64 past 2^53 raises).
pub(crate) fn non_nan(col: &Column, op: &str) -> PyResult<Vec<f64>> {
    Ok(col.to_f64_domain(op).map_err(pyerr)?.into_iter().filter(|x| !x.is_nan()).collect())
}

/// A 1-row column repeated to `n` rows.
pub(crate) fn broadcast(cell: &Column, n: usize) -> Column {
    cell.take(&vec![0; n])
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
/// ([`crate::coerce::numpy_bools`]): its bytes are never seen as Rust `bool`s.
pub(crate) struct BoolMask(Vec<bool>);

impl BoolMask {
    pub(crate) fn values(&self) -> std::borrow::Cow<'_, [bool]> {
        std::borrow::Cow::Borrowed(&self.0)
    }
}

/// Recognise a boolean-mask key (`s[mask]` / `df[mask] = v`): a boolean Series, a
/// boolean ndarray, or a non-empty `list[bool]`. Returns `None` for any other key
/// so the caller can fall through to its label / position / column handling.
pub(crate) fn bool_mask_key<'a>(
    key: &Bound<'_, PyAny>,
    labels: impl FnOnce() -> PyResult<std::borrow::Cow<'a, Index>>,
) -> PyResult<Option<BoolMask>> {
    if key.is_instance_of::<PyString>() || key.is_instance_of::<PySlice>() {
        return Ok(None);
    }
    if let Ok(s) = key.extract::<PyRef<PySeries>>() {
        return Ok(match s.inner.data().view() {
            ColumnView::Bool(..) => {
                require_aligned(labels()?.as_ref(), s.inner.index())?;
                Some(BoolMask(bool_mask_vec(s.inner.data())?))
            },
            _ => None,
        });
    }
    if let Some(bits) = crate::coerce::numpy_bools(key)? {
        // MaskedArray is an ndarray subclass: its validity is read with its buffer.
        if let Some(col) = crate::coerce::masked_array_column(key)? {
            return Ok(Some(BoolMask(bool_mask_vec(&col)?)));
        }
        return Ok(Some(BoolMask(bits)));
    }
    match applies(key.extract::<Vec<bool>>())? {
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
            Some(o) if is_na_like_py(o)? => Ok(Fill::Na),
            Some(o) => {
                if let Ok(ser) = o.extract::<PyRef<PySeries>>() {
                    require_aligned(s.index(), ser.inner.index())?;
                    return Ok(Fill::Series(ser.inner.data().clone()));
                }
                Ok(Fill::Scalar(FillScalar::of(o)?))
            }
        }
    }

    /// The length-`n` fill column for a `dtype` column, plus the dtype it contributes.
    pub(crate) fn column(&self, dtype: DType, n: usize) -> PyResult<(Column, DType)> {
        match self {
            // the default fill is a dtype-preserving all-NA column (str -> NA str,
            // datetime -> NaT, int/bool -> their NA), so a str/datetime `where` keeps
            // its kept values instead of funneling them to NaN.
            Fill::Na => Ok((Column::na_of(dtype, n), dtype)),
            Fill::Series(col) => Ok((col.clone(), col.dtype())),
            Fill::Scalar(scalar) => scalar.column(dtype, n),
        }
    }
}

/// What a scalar fill is, decided by the value alone ([`FillScalar::of`]).
enum FillKind {
    Text(String),
    /// A `Timestamp`, `datetime` / `date` or `np.datetime64`, parsed for the datetime
    /// column it fills.
    Instant,
    Bool(bool),
    Int(i64),
    /// A float, or an integer past int64 that float64 holds exactly.
    Float(f64),
}

/// A scalar fill: the shared typed-scalar rule of the Series and the (per-column)
/// DataFrame `where` / `mask` / `fillna` surfaces. The value is read once: a value of
/// none of the fill kinds is a `TypeError` whatever the data, and only `TypeError` /
/// `OverflowError` mean "not this kind" ([`applies`]) — an error the value's own
/// conversion raises (`__float__`, `__index__`) propagates. Per column ([`column`])
/// a str scalar fills a str column, an instant or a datetime string a datetime column,
/// a bool / number a numeric-family column; an incompatible scalar (a number into a
/// str or datetime column) is a `TypeError` — never a silent numeric -> non-numeric
/// coercion.
///
/// [`column`]: FillScalar::column
pub(crate) struct FillScalar<'a, 'py> {
    value: &'a Bound<'py, PyAny>,
    kind: FillKind,
}

impl<'a, 'py> FillScalar<'a, 'py> {
    pub(crate) fn of(value: &'a Bound<'py, PyAny>) -> PyResult<Self> {
        let kind = if let Ok(text) = value.extract::<String>() {
            FillKind::Text(text)
        } else if crate::coerce::is_datetime_like(value) {
            FillKind::Instant
        } else if let Some(b) = applies(value.extract::<bool>())? {
            FillKind::Bool(b)
        } else if let Some(i) = applies(value.extract::<i64>())? {
            FillKind::Int(i)
        } else if applies(value.extract::<f64>())?.is_some() {
            FillKind::Float(scalar_to_column(value, DType::F64)?.to_f64_vec()[0])
        } else {
            return Err(PyTypeError::new_err(format!(
                "fill must be a number, a bool, a string, an instant, volas.NA or a Series, not {}",
                value.get_type().name()?
            )));
        };
        Ok(FillScalar { value, kind })
    }

    /// The scalar broadcast to `n` rows for a `dtype` column, plus the dtype it
    /// contributes.
    pub(crate) fn column(&self, dtype: DType, n: usize) -> PyResult<(Column, DType)> {
        let not_numeric = || PyTypeError::new_err("fill must be a number, a matching-dtype scalar, or a Series");
        match (dtype, &self.kind) {
            (DType::Utf8, FillKind::Text(text)) => Ok((Column::str(vec![text.clone(); n]), DType::Utf8)),
            (DType::Utf8, _) => Err(PyTypeError::new_err("fill for a str column must be a string")),
            // a bare number is not a datetime: an instant or a datetime string only, so
            // a number cannot silently become an epoch-ns instant.
            (DType::Datetime, FillKind::Instant | FillKind::Text(_)) => {
                Ok((Column::datetime(vec![parse_ts(self.value)?; n]), DType::Datetime))
            }
            (DType::Datetime, _) => Err(PyTypeError::new_err(
                "fill for a datetime column must be a Timestamp, a datetime or a datetime string, not a number",
            )),
            (_, FillKind::Text(_) | FillKind::Instant) => Err(not_numeric()),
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

/// Element-wise boolean logic -> bool Series (both operands coerced to bool).
pub(crate) fn series_logical(s: &Series, other: &Bound<'_, PyAny>, op: BoolOp) -> PyResult<PySeries> {
    let n = s.data().len();
    let rhs: Column = if let Ok(o) = other.extract::<PyRef<PySeries>>() {
        require_aligned(s.index(), o.inner.index())?;
        o.inner.data().clone()
    } else if let Some(values) = array_operand(s, other)? {
        values
    } else if is_na_like_py(other)? {
        // a missing scalar (None / NaN / volas.NA / pd.NA) is an unknown truth
        // value: Kleene NA, never a present `NaN != 0 == True`
        Column::na_of(DType::Bool, n)
    } else if let Some(b) = applies(other.extract::<bool>())? {
        Column::bool(vec![b; n])
    } else if let Some(x) = applies(other.extract::<f64>())? {
        Column::bool(vec![x != 0.0; n])
    } else {
        return Err(PyTypeError::new_err(
            "unsupported operand for a Series logical op",
        ));
    };
    // Kleene three-valued logic, propagating volas.NA.
    col_to_series(s, s.data().logical(&rhs, op).map_err(pyerr)?)
}

pub(crate) fn strided(start: isize, stop: isize, step: isize) -> Vec<usize> {
    let mut out = Vec::new();
    if step > 0 {
        let mut i = start;
        while i < stop {
            out.push(i as usize);
            i += step;
        }
    } else if step < 0 {
        let mut i = start;
        while i > stop {
            out.push(i as usize);
            i += step;
        }
    }
    out
}
