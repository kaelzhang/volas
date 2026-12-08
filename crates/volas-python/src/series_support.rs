//! Free helpers backing the Series surface (arith / compare / logical
//! resolution, the typed-scalar fill, slicing, and small constructors).

use volas_core::ColumnView;
use volas_core::column::selection::{Keep, Replacement, Selection, selection_peak_bytes};
use volas_core::materialization::MemoryBudget;
use std::sync::Arc;

use numpy::PyArrayDescrMethods;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyInt, PySlice, PyString};
use volas_core::{
    ArithOp, BinOp, BoolOp, CmpOp, Column, DType, Index, Operand, Series,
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
    Ok(bool_mask_slice(col)?.to_vec())
}

pub(crate) fn bool_mask_slice(col: &Column) -> PyResult<&[bool]> {
    let ColumnView::Bool(values, validity) = col.view() else {
        return Err(PyTypeError::new_err("boolean mask/condition must be a boolean column"));
    };
    if validity.has_nulls() {
        return Err(PyValueError::new_err(
            "boolean mask/condition contains volas.NA; an unknown signal is not \
             treated as False — fill or drop the NA before masking",
        ));
    }
    Ok(values)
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

    pub(crate) fn apply_keep(&self, col: &Column, keep: Keep<'_>) -> PyResult<Column> {
        if (0..col.len()).all(keep.predicate(col)) {
            return Ok(col.clone());
        }
        match self {
            Fill::Na => apply_selection(col, keep, Replacement::Missing),
            Fill::Series(other) => apply_selection(col, keep, Replacement::Aligned(other)),
            Fill::Scalar(scalar) => scalar.apply_keep(col, keep),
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
/// value's numeric conversion protocols propagate. Per column
/// a str scalar fills a str column, an instant or a datetime string a datetime column,
/// a bool / number a numeric-family column; an incompatible scalar (a number into a
/// str or datetime column) is a `TypeError` — never a silent numeric -> non-numeric
/// coercion.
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

    pub(crate) fn apply_keep(&self, col: &Column, keep: Keep<'_>) -> PyResult<Column> {
        self.with_replacement(col.dtype(), |replacement| apply_selection(col, keep, replacement))
    }

    fn with_replacement<T>(
        &self,
        dtype: DType,
        apply: impl FnOnce(Replacement<'_>) -> PyResult<T>,
    ) -> PyResult<T> {
        if dtype == DType::Utf8 {
            let text = self.text()?.ok_or_else(|| PyTypeError::new_err("fill for a str column must be a string"))?;
            return apply(Replacement::Text(&text));
        }
        let cell = match (dtype, &self.kind) {
            (DType::Datetime, _) => {
                let instant = self.scalar.datetime_candidate().ok_or_else(|| PyTypeError::new_err(
                    "fill for a datetime column must be a Timestamp, a datetime or a datetime string, not a number",
                ))??;
                Column::datetime(vec![instant])
            }
            (_, FillKind::Text | FillKind::Instant) => return Err(self.not_numeric_err()),
            (DType::Bool, FillKind::Bool(b)) => Column::bool(vec![*b]),
            (DType::Bool, FillKind::Int(i)) if *i == 0 || *i == 1 => Column::bool(vec![*i == 1]),
            (DType::Bool, FillKind::Float(x)) if *x == 0.0 || *x == 1.0 => Column::bool(vec![*x != 0.0]),
            (DType::Bool, _) => return Err(PyTypeError::new_err("fill for a bool column must be a bool (or 0/1)")),
            (_, FillKind::Bool(b)) => Column::bool(vec![*b]),
            (_, FillKind::Int(i)) => Column::i64(vec![*i]),
            (DType::F32, FillKind::WideInt { integer, exact }) => {
                let narrow = *exact as f32;
                if f64::from(narrow) != *exact {
                    return Err(PyTypeError::new_err(format!(
                        "{integer} is not exactly representable as float32"
                    )));
                }
                Column::f32(vec![narrow])
            }
            (_, FillKind::WideInt { exact, .. }) => Column::f64(vec![*exact]),
            (_, FillKind::Float(x)) => Column::f64(vec![*x]),
        };
        apply(Replacement::Cell(&cell))
    }
}

fn apply_selection(col: &Column, keep: Keep<'_>, replacement: Replacement<'_>) -> PyResult<Column> {
    execute_selection(col, keep, replacement, &mut MemoryBudget::host_default())
}

fn execute_selection(
    col: &Column, keep: Keep<'_>, replacement: Replacement<'_>, budget: &mut MemoryBudget,
) -> PyResult<Column> {
    Selection::new(col, keep, replacement)
        .and_then(|selection| selection.execute(budget))
        .map_err(pyerr)
}

pub(crate) fn select_with_budget(
    col: &Column, keep: Keep<'_>, fill: Option<&FillScalar<'_, '_>>, budget: &mut MemoryBudget,
) -> PyResult<Column> {
    if (0..col.len()).all(keep.predicate(col)) {
        return Ok(col.clone());
    }
    match fill {
        Some(fill) => fill.with_replacement(col.dtype(), |replacement| {
            execute_selection(col, keep, replacement, budget)
        }),
        None => execute_selection(col, keep, Replacement::Missing, budget),
    }
}

/// Exact output storage for the frame caller's cumulative admission.
pub(crate) fn select_output_bytes(
    col: &Column,
    fill: Option<&FillScalar<'_, '_>>,
    mut keep_at: impl FnMut(usize) -> bool,
) -> PyResult<u128> {
    if let Some(fill) = fill {
        fill.with_replacement(col.dtype(), |replacement| {
            selection_peak_bytes(col, &replacement, &mut keep_at).map_err(pyerr)
        })
    } else {
        selection_peak_bytes(col, &Replacement::Missing, &mut keep_at).map_err(pyerr)
    }
}

/// An integer or boolean scalar becomes one typed cell for a bitwise operation.
fn bitwise_cell(other: &Bound<'_, PyAny>, lhs: &Column) -> PyResult<Column> {
    lhs.require_bitwise_dtype().map_err(pyerr)?;
    let scalar = CellScalar::of(other)?;
    let dtype_error = || PyTypeError::new_err("bitwise operands require boolean or integer dtype");
    if scalar.is_text() || scalar.is_instant() {
        return Err(dtype_error());
    }
    if let Some(flag) = scalar.bool_value() {
        return Ok(Column::bool(vec![flag]));
    }
    let value = scalar.value();
    if let Some(integer) = crate::convert::index_integer(value)? {
        use crate::array_like::{NumpyKind, numpy_dtype};
        if numpy_dtype(value)?.is_some_and(|dtype| {
            NumpyKind::of_dtype(&dtype) == NumpyKind::Signed && dtype.itemsize() == 4
        }) {
            return Ok(Column::i32(vec![integer.extract::<i32>()?]));
        }
        return match integer.extract::<i64>() {
            Ok(integer) => Ok(Column::i64(vec![integer])),
            // An arbitrarily large integer still supplies truth to a bool operand.
            Err(_) if lhs.dtype() == DType::Bool => Ok(Column::bool(vec![integer.is_truthy()?])),
            Err(err) => Err(err),
        };
    }
    if scalar.is_na()? {
        scalar.require_missing_operand_dtype(lhs.dtype())?;
        // The core recognizes a missing float cell as untyped, keeping the
        // other operand's dtype.
        return Ok(Column::f64(vec![f64::NAN]));
    }
    if value.get_type().hasattr("__float__")? {
        return Err(dtype_error());
    }
    Err(PyTypeError::new_err("unsupported operand for a Series logical op"))
}

/// Element-wise bitwise operations over aligned columns or a single scalar cell.
pub(crate) fn series_logical(s: &Series, other: &Bound<'_, PyAny>, op: BoolOp) -> PyResult<PySeries> {
    let rhs = if let Some(o) = borrowed::<PySeries>(other)? {
        require_aligned(s.index(), o.inner.index())?;
        Rhs::Column(o.inner.data().clone())
    } else if let Some(values) = array_operand(s, other)? {
        Rhs::Column(values)
    } else {
        Rhs::Cell(bitwise_cell(other, s.data())?)
    };
    let operand = match &rhs {
        Rhs::Column(column) => Operand::Column(column),
        Rhs::Cell(cell) => Operand::Cell { cell, reflected: false },
    };
    col_to_series(s, s.data().logical(operand, op).map_err(pyerr)?)
}
