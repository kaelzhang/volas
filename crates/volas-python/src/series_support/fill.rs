use super::*;
use volas_core::column::selection::Selection;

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
}

#[derive(Clone, Copy)]
pub(super) enum FillTarget {
    Series,
    Frame,
}

/// What a scalar fill is, decided by the value alone ([`FillScalar::of_series`] / [`FillScalar::of_frame`]).
pub(super) enum FillKind<'py> {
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
        if crate::array_detect::is_array(value)? {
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

pub(crate) fn fill_nan_selection_funded(
    col: &Column,
    replacement: Replacement<'_>,
    budget: &MemoryBudget,
) -> volas_core::Result<Column> {
    Selection::new_replace_nan(col, replacement)?.execute(budget)
}

/// Whether at least one known condition selects the replacement.
pub(crate) fn needs_replacement(condition: &Column, keep_on_true: bool) -> bool {
    condition.needs_replacement(keep_on_true)
}

/// Element-wise bitwise operations over aligned columns or a single scalar cell.
pub(crate) fn series_logical(
    s: &Series,
    other: &Bound<'_, PyAny>,
    op: BoolOp,
) -> PyResult<PySeries> {
    let mut budget = crate::try_tracked()?;
    let rhs = if let Some(o) = borrowed::<PySeries>(other)? {
        require_aligned(s.index(), o.inner.index())?;
        Rhs::Column(o.inner.data().clone())
    } else if let Some(values) = array_operand_in(s, other, &mut budget)? {
        Rhs::Column(values)
    } else {
        let mut cell = CellScalar::bitwise_operand(other, s.dtype())?;
        cell.admit_on(&budget, "bitwise operand").map_err(pyerr)?;
        Rhs::Cell(cell)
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
            data.logical_funded(operand, op, &budget)
        })
        .map_err(pyerr)?;
    col_to_series(s, out)
}
