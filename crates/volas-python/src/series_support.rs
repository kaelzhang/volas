//! Free helpers backing the Series surface (arith / compare / logical
//! resolution, the typed-scalar fill, slicing, and small constructors).

use std::sync::Arc;
use volas_core::column::selection::{Keep, Replacement, Selection};
use volas_core::materialization::MemoryBudget;
use volas_core::ColumnView;

use pyo3::prelude::*;
use pyo3::types::{PyInt, PySlice, PyString};
use volas_core::{ArithOp, BinOp, BoolOp, CmpOp, Column, DType, Index, Operand, Series};

use crate::cell_scalar::CellScalar;
use crate::coerce::{applies, pyany_to_column};
use crate::convert::{borrowed, index_integer, slice_indices};
use crate::errors::pyerr;
use crate::series::PySeries;

pub(crate) type AliasSnapshot<T> = (Option<Py<T>>, Option<Py<T>>);

/// Snapshot `key` / `value` when either aliases `slf` before taking an exclusive
/// mutable borrow of `slf` for `__setitem__`.
pub(crate) fn snapshot_self_alias<'py, T>(
    slf: &Bound<'py, T>,
    key: &Bound<'py, PyAny>,
    value: &Bound<'py, PyAny>,
    copy: impl Fn(&T) -> PyResult<T>,
) -> PyResult<AliasSnapshot<T>>
where
    T: pyo3::PyClass + Into<pyo3::PyClassInitializer<T>>,
{
    let py = slf.py();
    let own_key = if slf.as_any().is(key) {
        Some(Py::new(py, copy(&*slf.try_borrow()?)?)?)
    } else {
        None
    };
    let own_value = if slf.as_any().is(value) {
        Some(match &own_key {
            Some(c) => c.clone_ref(py),
            None => Py::new(py, copy(&*slf.try_borrow()?)?)?,
        })
    } else {
        None
    };
    Ok((own_key, own_value))
}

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
    Ok(Rhs::Cell(
        CellScalar::of(other)?.arithmetic_operand(s.data().dtype())?,
    ))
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
    fn apply(&self, py: Python<'_>, left: &Column, swap: bool, op: ArithOp) -> PyResult<Column> {
        py.detach(|| match self {
            Rhs::Column(rhs) if swap => rhs.arith_in_budget(Operand::Column(left), op, &mut host()),
            Rhs::Column(rhs) => left.arith_in_budget(Operand::Column(rhs), op, &mut host()),
            Rhs::Cell(cell) => left.arith_in_budget(
                Operand::Cell {
                    cell,
                    reflected: swap,
                },
                op,
                &mut host(),
            ),
        })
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
    let values = pyany_to_column(other, None)?;
    if values.len() != s.len() {
        return Err(crate::errors::val_err(format!(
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
        a.try_slice(0, 0)
            .map_err(pyerr)?
            .require_aligned(&b.try_slice(0, 0).map_err(pyerr)?)
            .map_err(pyerr)?;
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
        inner: Series::new(s.name().map(str::to_owned), data, Arc::clone(s.index()))
            .map_err(pyerr)?,
    })
}

/// The pandas `describe` row labels (the index of a describe result).
pub(crate) fn describe_labels() -> Vec<String> {
    ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
        .iter()
        .map(|s| s.to_string())
        .collect()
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
    let rhs = series_rhs(s, other)?;
    col_to_series(s, rhs.apply(other.py(), s.data(), swap, ArithOp::Bin(op))?)
}

/// A Series `/` op (always float). `swap` reflects it (`__rtruediv__`).
pub(crate) fn series_div(s: &Series, other: &Bound<'_, PyAny>, swap: bool) -> PyResult<PySeries> {
    let rhs = series_rhs(s, other)?;
    col_to_series(s, rhs.apply(other.py(), s.data(), swap, ArithOp::Div)?)
}

/// A Series `//` op (floor division, dtype-preserving). `swap` reflects it
/// (`__rfloordiv__`).
pub(crate) fn series_floordiv(
    s: &Series,
    other: &Bound<'_, PyAny>,
    swap: bool,
) -> PyResult<PySeries> {
    let rhs = series_rhs(s, other)?;
    col_to_series(s, rhs.apply(other.py(), s.data(), swap, ArithOp::FloorDiv)?)
}

/// Element-wise comparison -> bool Series (positional), dtype-aware via
/// [`Column::compare`]: `str` / `datetime` / `bool` compare by native value (no f64
/// funnel), numeric exactly (no float64 round trip). Missing slots produce unknown Booleans.
/// The right operand is built to the left column's dtype (a str scalar for a str
/// column, a parsed timestamp for a datetime column, a number for a numeric one).
pub(crate) fn series_cmp(s: &Series, other: &Bound<'_, PyAny>, op: CmpOp) -> PyResult<PySeries> {
    let py = other.py();
    let data = s.data();
    let out = if let Some(o) = borrowed::<PySeries>(other)? {
        require_aligned(s.index(), o.inner.index())?;
        let rhs = o.inner.data().clone();
        py.detach(|| data.compare(&rhs, op)).map_err(pyerr)?
    } else if let Some(values) = array_operand(s, other)? {
        py.detach(|| data.compare(&values, op)).map_err(pyerr)?
    } else {
        let scalar = CellScalar::of(other)?;
        if data.dtype() == DType::Utf8 {
            if let Some(text) = scalar.text()? {
                let text = text.to_cow()?;
                let text_ref: &str = &text;
                return col_to_series(s, py.detach(|| data.compare_str_scalar(text_ref, op)).map_err(pyerr)?);
            }
        }
        if data.dtype() == DType::Datetime {
            if let Some(text) = scalar.text()? {
                let text = text.to_cow()?;
                let text_ref: &str = &text;
                return col_to_series(s, py.detach(|| compare_datetime_text(data, text_ref, op))?);
            }
        }
        let cell = scalar.comparison(data.dtype())?;
        py.detach(|| {
            data.compare(
                Operand::Cell {
                    cell: &cell,
                    reflected: false,
                },
                op,
            )
        })
        .map_err(pyerr)?
    };
    col_to_series(s, out)
}

/// Compare a datetime column against a text scalar using [`volas_core::datetime::locate_ns_in_tz`].
/// Text beyond nanosecond precision lies strictly between `floor` and `ceil = floor + 1`:
/// `>=`/`>` compare against `ceil`, `<=`/`<` against `floor`, `==` is all False, `!=` all True,
/// preserving missing-cell validity.
pub(crate) fn compare_datetime_text(col: &Column, text: &str, op: CmpOp) -> PyResult<Column> {
    if volas_core::datetime::is_nat_text(text) {
        let cell = Column::na_of(DType::Datetime, 1).map_err(pyerr)?;
        return col
            .compare(Operand::Cell { cell: &cell, reflected: false }, op)
            .map_err(pyerr);
    }
    match volas_core::datetime::locate_ns_in_tz(text, &volas_core::tz::Tz::Naive).map_err(pyerr)? {
        volas_core::datetime::TextInstant::Exact(ns) => {
            let cell = Column::datetime(vec![ns]).map_err(pyerr)?;
            col.compare(Operand::Cell { cell: &cell, reflected: false }, op)
                .map_err(pyerr)
        }
        volas_core::datetime::TextInstant::Between { floor, ceil } => match op {
            CmpOp::Ge | CmpOp::Gt => {
                let cell = Column::datetime(vec![ceil]).map_err(pyerr)?;
                col.compare(Operand::Cell { cell: &cell, reflected: false }, CmpOp::Ge)
                    .map_err(pyerr)
            }
            CmpOp::Le | CmpOp::Lt => {
                let cell = Column::datetime(vec![floor]).map_err(pyerr)?;
                col.compare(Operand::Cell { cell: &cell, reflected: false }, CmpOp::Le)
                    .map_err(pyerr)
            }
            CmpOp::Eq => {
                let values = volas_core::repeat_rows(false, col.len(), "comparison result").map_err(pyerr)?;
                Column::bool_with(values, col.validity().clone()).map_err(pyerr)
            }
            CmpOp::Ne => {
                let values = volas_core::repeat_rows(true, col.len(), "comparison result").map_err(pyerr)?;
                Column::bool_with(values, col.validity().clone()).map_err(pyerr)
            }
        },
    }
}

/// A one-dimensional boolean selector with its source validity intact.
pub(crate) enum BoolMask {
    Plain(Vec<bool>),
    Column(Column),
}

impl BoolMask {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Plain(bits) => bits.len(),
            Self::Column(col) => col.len(),
        }
    }

    pub(crate) fn write_values(&self) -> PyResult<&[bool]> {
        match self {
            Self::Plain(bits) => Ok(bits),
            Self::Column(col) => {
                let ColumnView::Bool(bits, validity) = col.view() else {
                    return Err(pyerr(volas_core::VolasError::DType(
                        "boolean mask must be a boolean column".into(),
                    )));
                };
                if validity.has_nulls() {
                    return Err(pyerr(volas_core::VolasError::Value(
                        "boolean assignment mask contains volas.NA".into(),
                    )));
                }
                Ok(bits)
            }
        }
    }

    pub(crate) fn positions(&self, writing: bool) -> PyResult<Vec<usize>> {
        if !writing {
            if let Self::Column(col) = self {
                return col
                    .true_positions(&mut MemoryBudget::host_default())
                    .map_err(pyerr);
            }
        }
        let bits = self.write_values()?;
        let mut positions =
            volas_core::reserve_rows(bits.iter().filter(|&&bit| bit).count(), "boolean selection")
                .map_err(pyerr)?;
        positions.extend(
            bits.iter()
                .enumerate()
                .filter_map(|(i, &bit)| bit.then_some(i)),
        );
        Ok(positions)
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
            return Err(crate::errors::type_err(format!(
                "a {r}-D {} is not a one-dimensional selector",
                key.get_type().name()?
            )));
        }
    }
    if let Some(s) = borrowed::<PySeries>(key)? {
        return Ok(match s.inner.data().view() {
            ColumnView::Bool(..) => {
                require_aligned(labels()?.as_ref(), s.inner.index())?;
                Some(BoolMask::Column(s.inner.data().clone()))
            }
            _ => None,
        });
    }
    if key.cast::<numpy::PyArray1<bool>>().is_ok() {
        // Resolve a MaskedArray before reading raw ndarray values.
        if let Some(col) = crate::coerce::masked_array_column(key)? {
            return Ok(Some(BoolMask::Column(col)));
        }
        return Ok(crate::numpy_input::numpy_bools(key)?.map(BoolMask::Plain));
    }
    match applies(crate::sequence::sequence_items::<bool>(key, "mask values"))? {
        Some(m) if !m.is_empty() => Ok(Some(BoolMask::Plain(m))),
        _ => Ok(None),
    }
}

/// Replacement admitted when a selection reads it. Symbolic NA preserves the
/// source dtype. A Series contributes its index-aligned column.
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
    /// A `NaT` scalar (`pd.NaT`, `np.datetime64('NaT')`): missing for datetime only.
    MissingInstant,
    Bool(bool),
    Int(i64),
    Float(f64),
    /// An integer outside int64, converted to float only when filling a numeric column.
    WideInt(Bound<'py, PyInt>),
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
        if scalar.is_missing_symbol() && !scalar.is_missing_instant() {
            return Ok(None);
        }
        if scalar.is_missing_instant() {
            return Ok(Some(FillScalar {
                scalar,
                kind: FillKind::MissingInstant,
                target,
            }));
        }
        let value = scalar.value();
        let invalid = || -> PyResult<PyErr> {
            let name = value.get_type().name()?;
            let expected = match target {
                FillTarget::Series => {
                    "a number, a bool, a string, an instant, volas.NA or a Series"
                }
                FillTarget::Frame => "a number, a bool, a string, an instant or volas.NA",
            };
            Ok(pyerr(volas_core::VolasError::DType(format!(
                "fill must be {expected}, not {name}"
            ))))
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
            if let Some(i) = crate::convert::try_py_int_i64(&integer) {
                FillKind::Int(i)
            } else {
                FillKind::WideInt(integer)
            }
        } else if let Some(x) = crate::cell_scalar::float_operand(value)? {
            FillKind::Float(x)
        } else {
            return Err(invalid()?);
        };
        Ok(Some(FillScalar {
            scalar,
            kind,
            target,
        }))
    }

    /// The fill text, `None` for any other fill: read through the scalar, which unboxes
    /// it once, the first time a str column takes it, so a fill no str column takes is
    /// never copied.
    fn text(&self) -> PyResult<Option<std::borrow::Cow<'_, str>>> {
        self.scalar.text()?.map(|text| text.to_cow()).transpose()
    }

    fn not_numeric_err(&self) -> PyErr {
        pyerr(volas_core::VolasError::DType(
            match self.target {
                FillTarget::Series => "fill must be a number, a matching-dtype scalar, or a Series",
                FillTarget::Frame => "fill must be a number or a matching-dtype scalar",
            }
            .into(),
        ))
    }

    pub(crate) fn apply_keep(&self, col: &Column, keep: Keep<'_>) -> PyResult<Column> {
        if let Keep::ValidOrBeyondLimit { limit } = keep {
            if limit == Some(0) || !col.has_missing() {
                if matches!(self.target, FillTarget::Series) {
                    self.with_replacement(col.dtype(), |_| Ok(()))?;
                }
                return Ok(col.clone());
            }
        }
        self.with_replacement(col.dtype(), |replacement| {
            apply_selection(col, keep, replacement)
        })
    }

    pub(crate) fn with_replacement<T>(
        &self,
        dtype: DType,
        apply: impl FnOnce(Replacement<'_>) -> PyResult<T>,
    ) -> PyResult<T> {
        self.scalar.require_missing_operand_dtype(dtype)?;
        if matches!(self.kind, FillKind::MissingInstant) {
            return apply(Replacement::Missing);
        }
        if dtype == DType::Utf8 {
            let text = self.text()?.ok_or_else(|| {
                pyerr(volas_core::VolasError::DType(
                    "fill for a str column must be a string".into(),
                ))
            })?;
            return apply(Replacement::Text(&text));
        }
        let cell = match (dtype, &self.kind) {
            (DType::Datetime, _) => {
                let instant = self.scalar.datetime_candidate().ok_or_else(|| pyerr(volas_core::VolasError::DType(
                    "fill for a datetime column must be a Timestamp, a datetime or a datetime string, not a number".into(),
                )))??;
                if instant == volas_core::datetime::NAT {
                    return apply(Replacement::Missing);
                }
                Column::datetime(vec![instant]).map_err(pyerr)?
            }
            (_, FillKind::Text | FillKind::Instant | FillKind::MissingInstant) => {
                return Err(self.not_numeric_err());
            }
            (DType::Bool, _) => self.scalar.bool_cell()?,
            (_, FillKind::Bool(b)) => Column::bool(vec![*b]),
            (_, FillKind::Int(i)) => Column::i64(vec![*i]),
            (DType::F32, FillKind::WideInt(integer)) => {
                let narrow = crate::cell_scalar::wide_integer_as_float(integer, DType::F32)? as f32;
                Column::f32(vec![narrow])
            }
            (_, FillKind::WideInt(integer)) => {
                let exact = crate::cell_scalar::wide_integer_as_float(integer, DType::F64)?;
                Column::f64(vec![exact])
            }
            (_, FillKind::Float(x)) => Column::f64(vec![*x]),
        };
        apply(Replacement::Cell(&cell))
    }
}

fn apply_selection(col: &Column, keep: Keep<'_>, replacement: Replacement<'_>) -> PyResult<Column> {
    execute_selection(col, keep, replacement, &mut MemoryBudget::host_default())
}

fn execute_selection(
    col: &Column,
    keep: Keep<'_>,
    replacement: Replacement<'_>,
    budget: &mut MemoryBudget,
) -> PyResult<Column> {
    Selection::new(col, keep, replacement)
        .and_then(|selection| selection.execute(budget))
        .map_err(pyerr)
}

pub(crate) fn select_with_budget(
    col: &Column,
    keep: Keep<'_>,
    fill: Option<&FillScalar<'_, '_>>,
    budget: &mut MemoryBudget,
) -> PyResult<Column> {
    match fill {
        Some(fill) => fill.with_replacement(col.dtype(), |replacement| {
            execute_selection(col, keep, replacement, budget)
        }),
        None => execute_selection(col, keep, Replacement::Missing, budget),
    }
}

/// Price the same three-state selection that will be executed.
pub(crate) fn select_output_bytes(
    col: &Column,
    keep: Keep<'_>,
    fill: Option<&FillScalar<'_, '_>>,
) -> PyResult<u128> {
    fn price(col: &Column, keep: Keep<'_>, replacement: Replacement<'_>) -> PyResult<u128> {
        Selection::new(col, keep, replacement)
            .map(|selection| selection.peak_bytes())
            .map_err(pyerr)
    }
    match fill {
        Some(fill) => {
            fill.with_replacement(col.dtype(), |replacement| price(col, keep, replacement))
        }
        None => price(col, keep, Replacement::Missing),
    }
}

/// Whether at least one known condition selects the replacement.
pub(crate) fn needs_replacement(condition: &Column, keep_on_true: bool) -> bool {
    let ColumnView::Bool(values, valid) = condition.view() else {
        unreachable!("condition dtype was checked");
    };
    (0..condition.len()).any(|row| valid.is_valid(row) && values[row] != keep_on_true)
}

/// Element-wise bitwise operations over aligned columns or a single scalar cell.
pub(crate) fn series_logical(
    s: &Series,
    other: &Bound<'_, PyAny>,
    op: BoolOp,
) -> PyResult<PySeries> {
    let rhs = if let Some(o) = borrowed::<PySeries>(other)? {
        require_aligned(s.index(), o.inner.index())?;
        Rhs::Column(o.inner.data().clone())
    } else if let Some(values) = array_operand(s, other)? {
        Rhs::Column(values)
    } else {
        Rhs::Cell(CellScalar::bitwise_operand(other, s.dtype())?)
    };
    let py = other.py();
    let data = s.data();
    let out = py
        .detach(|| {
            let operand = match &rhs {
                Rhs::Column(column) => Operand::Column(column),
                Rhs::Cell(cell) => Operand::Cell {
                    cell,
                    reflected: false,
                },
            };
            data.logical(operand, op)
        })
        .map_err(pyerr)?;
    col_to_series(s, out)
}
