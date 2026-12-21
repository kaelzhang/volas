use super::*;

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

pub(super) fn apply_selection(col: &Column, keep: Keep<'_>, replacement: Replacement<'_>) -> PyResult<Column> {
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "selected column bytes").map_err(pyerr)?;
    execute_selection_funded(col, keep, replacement, false, &mut res).map_err(pyerr)
}

pub(crate) fn fill_nan_selection_funded(
    col: &Column,
    replacement: Replacement<'_>,
    budget: &MemoryBudget,
) -> volas_core::Result<Column> {
    match col.known_has_nan() {
        Some(false) => {
            check_selection_shape(col, &replacement)?;
            check_selection_domain(col.dtype(), &replacement)?;
            return Ok(col.clone());
        }
        Some(true) => {
            check_selection_shape(col, &replacement)?;
            check_selection_domain(col.dtype(), &replacement)?;
        }
        None => {}
    }
    let mut res = budget.try_reserve(0, "fill NaN values")?;
    execute_selection_funded(col, Keep::ValidOrBeyondLimit { limit: None }, replacement, true, &mut res)
}

pub(crate) fn select_funded(
    col: &Column,
    keep: Keep<'_>,
    fill: Option<&FillScalar<'_, '_>>,
    res: &mut MemoryReservation,
) -> PyResult<Column> {
    let mut run = |replacement: Replacement<'_>| {
        execute_selection_funded(col, keep, replacement, false, res).map_err(pyerr)
    };
    match fill {
        Some(fill) => fill.with_replacement(col.dtype(), run),
        None => run(Replacement::Missing),
    }
}

/// Price the same three-state selection that will be executed.
pub(crate) fn select_output_bytes(
    col: &Column,
    keep: Keep<'_>,
    fill: Option<&FillScalar<'_, '_>>,
) -> PyResult<u128> {
    let price = |replacement: Replacement<'_>| -> PyResult<u128> {
        let plan = plan_selection(col, keep, &replacement, false).map_err(pyerr)?;
        Ok(plan.payload_bytes_estimate(col.len()))
    };
    match fill {
        Some(fill) => fill.with_replacement(col.dtype(), price),
        None => price(Replacement::Missing),
    }
}

#[derive(Clone, Copy)]
enum SelCell<'a> {
    Missing,
    Int(i64),
    Float(f64),
    Float32(f32),
    Bool(bool),
    Text(&'a str),
    Instant(i64),
}

impl<'a> SelCell<'a> {
    fn read(column: &'a Column, i: usize) -> Self {
        if !column.is_valid(i) {
            return Self::Missing;
        }
        match column.view() {
            ColumnView::Str(v, _) => Self::Text(v.get(i)),
            ColumnView::Datetime(v, _) => Self::Instant(v[i]),
            ColumnView::F64(v, _) => Self::Float(v[i]),
            ColumnView::F32(v, _) => Self::Float32(v[i]),
            ColumnView::Bool(v, _) => Self::Bool(v[i]),
            ColumnView::I64(v, _) => Self::Int(v[i]),
            ColumnView::I32(v, _) => Self::Int(i64::from(v[i])),
        }
    }

    fn cast(self, target: DType) -> volas_core::Result<Self> {
        use volas_core::numeric::{exact_into, ExactTarget, ExactValue};
        Ok(match (self, target) {
            (Self::Missing, _)
            | (Self::Text(_), DType::Utf8)
            | (Self::Instant(_), DType::Datetime)
            | (Self::Bool(_), DType::Bool)
            | (Self::Int(_), DType::I64)
            | (Self::Float(_), DType::F64)
            | (Self::Float32(_), DType::F32) => self,
            (Self::Float32(value), _) => Self::Float(f64::from(value)).cast(target)?,
            (Self::Bool(value), target) if target.is_numeric() => {
                Self::Int(i64::from(value)).cast(target)?
            }
            (Self::Int(value), DType::I32) => {
                exact_into(ExactValue::Int(i128::from(value)), ExactTarget::I32)?;
                self
            }
            (Self::Int(value), DType::F64) => {
                Self::Float(exact_into(ExactValue::Int(i128::from(value)), ExactTarget::F64)?.as_f64())
            }
            (Self::Int(value), DType::F32) => {
                Self::Float32(exact_into(ExactValue::Int(i128::from(value)), ExactTarget::F32)?.as_f32())
            }
            (Self::Float(value), DType::F32) => {
                Self::Float32(exact_into(ExactValue::Float(value), ExactTarget::F32)?.as_f32())
            }
            (Self::Float(value), DType::I32 | DType::I64) => {
                let exact = ExactTarget::from_dtype(target).expect("integer selection target");
                Self::Int(exact_into(ExactValue::Float(value), exact)?.as_i64())
            }
            _ => {
                return Err(volas_core::VolasError::DType(format!(
                    "cannot store selected values in a {target} column"
                )))
            }
        })
    }
}

fn picked_cell<'a>(
    source: &'a Column,
    replacement: &'a Replacement<'_>,
    i: usize,
    keep: Option<bool>,
) -> SelCell<'a> {
    match keep {
        Some(true) => return SelCell::read(source, i),
        None => return SelCell::Missing,
        Some(false) => {}
    }
    match replacement {
        Replacement::Missing => SelCell::Missing,
        Replacement::Cell(other) => SelCell::read(other, 0),
        Replacement::Text(text) => SelCell::Text(text),
        Replacement::Aligned(other) => SelCell::read(other, i),
    }
}

fn keep_predicate<'a>(
    source: &'a Column,
    keep: Keep<'a>,
    replace_nan: bool,
) -> impl FnMut(usize) -> Option<bool> + 'a {
    let mut remaining = match keep {
        Keep::ValidOrBeyondLimit { limit } => limit.unwrap_or(usize::MAX),
        Keep::Condition { .. } => 0,
    };
    move |i| {
        if replace_nan {
            return Some(!source.is_nan_at(i));
        }
        match keep {
            Keep::Condition { values, keep_on_true } => {
                values.truth_at(i).map(|truth| truth == keep_on_true)
            }
            Keep::ValidOrBeyondLimit { .. } => {
                if remaining == 0 || source.is_valid(i) {
                    Some(true)
                } else {
                    remaining -= 1;
                    Some(false)
                }
            }
        }
    }
}

fn check_selection_shape(source: &Column, replacement: &Replacement<'_>) -> volas_core::Result<()> {
    match replacement {
        Replacement::Cell(other) if other.len() != 1 => {
            Err(volas_core::VolasError::Shape("selection replacement must have one cell".into()))
        }
        Replacement::Aligned(other) if source.len() != other.len() => {
            Err(volas_core::VolasError::Shape(format!(
                "column length mismatch: {} vs {}",
                source.len(),
                other.len()
            )))
        }
        Replacement::Aligned(_) => Ok(()),
        _ => Ok(()),
    }
}

fn check_selection_domain(source: DType, replacement: &Replacement<'_>) -> volas_core::Result<()> {
    let other = match replacement {
        Replacement::Missing => return Ok(()),
        Replacement::Text(_) => DType::Utf8,
        Replacement::Cell(other) | Replacement::Aligned(other) => other.dtype(),
    };
    if !source.accepts_write_from(other) {
        return Err(volas_core::VolasError::DType(format!(
            "cannot replace a {source} column with {other} values"
        )));
    }
    Ok(())
}

struct SelectionPlan {
    target: DType,
    changed: bool,
    missing: bool,
    all_missing: bool,
    str_payload: u128,
}

impl SelectionPlan {
    fn payload_bytes_estimate(&self, rows: usize) -> u128 {
        if !self.changed {
            return 0;
        }
        let validity = if self.missing && !self.all_missing && rows > 0 {
            (rows.div_ceil(64) as u128).saturating_mul(8)
        } else {
            0
        };
        let values = match self.target {
            DType::Utf8 => (rows as u128 + 1)
                .saturating_mul(8)
                .saturating_add(self.str_payload),
            DType::F64 | DType::I64 | DType::Datetime => (rows as u128).saturating_mul(8),
            DType::F32 | DType::I32 => (rows as u128).saturating_mul(4),
            DType::Bool => rows as u128,
        };
        values.saturating_add(validity)
    }
}

fn plan_selection(
    source: &Column,
    keep: Keep<'_>,
    replacement: &Replacement<'_>,
    replace_nan: bool,
) -> volas_core::Result<SelectionPlan> {
    if !replace_nan {
        if let Keep::Condition { values, .. } = keep {
            if values.len() != source.len() {
                return Err(volas_core::VolasError::Shape(format!(
                    "condition has {} entries but the operands have {}",
                    values.len(),
                    source.len()
                )));
            }
            if values.dtype() != DType::Bool {
                return Err(volas_core::VolasError::DType(
                    "selection requires a Boolean condition".into(),
                ));
            }
        }
    }
    check_selection_shape(source, replacement)?;
    check_selection_domain(source.dtype(), replacement)?;
    let target = {
        let dtype = source.dtype();
        let mut pred = keep_predicate(source, keep, replace_nan);
        let selected = (0..source.len()).find_map(|row| {
            if pred(row) != Some(false) {
                return None;
            }
            let cell = picked_cell(source, replacement, row, Some(false));
            (!matches!(cell, SelCell::Missing)).then_some(cell)
        });
        match selected {
            None => dtype,
            Some(cell) => {
                let cell = match cell {
                    SelCell::Float32(v) => SelCell::Float(f64::from(v)),
                    c => c,
                };
                if dtype == DType::Bool
                    || dtype.is_float() && !matches!(replacement, Replacement::Aligned(_))
                {
                    dtype
                } else if let Replacement::Cell(other) | Replacement::Aligned(other) = replacement {
                    let other_dt = other.dtype();
                    match (replacement, dtype, cell) {
                        (Replacement::Cell(_), DType::I32, SelCell::Int(v))
                            if i32::try_from(v).is_ok() =>
                        {
                            DType::I32
                        }
                        (Replacement::Cell(_), DType::I32, SelCell::Float(v))
                            if volas_core::fits(DType::I32, v) =>
                        {
                            DType::I32
                        }
                        (Replacement::Cell(_), DType::I32 | DType::I64, SelCell::Float(v))
                            if volas_core::fits(DType::I64, v) =>
                        {
                            DType::I64
                        }
                        _ if dtype == other_dt => dtype,
                        _ => volas_core::binary_supertype(dtype, other_dt),
                    }
                } else {
                    dtype
                }
            }
        }
    };
    let mut changed = target != source.dtype();
    let mut missing = false;
    let mut present = false;
    let mut str_payload = 0u128;
    let mut pred = keep_predicate(source, keep, replace_nan);
    for i in 0..source.len() {
        let k = pred(i);
        if k != Some(true) {
            changed |= source.is_valid(i)
                || k == Some(false) && !matches!(replacement, Replacement::Missing);
        }
        let value = picked_cell(source, replacement, i, k).cast(target)?;
        if matches!(value, SelCell::Missing) {
            missing = true;
        } else {
            present = true;
        }
        if let SelCell::Text(s) = value {
            str_payload += s.len() as u128;
        }
    }
    Ok(SelectionPlan {
        target,
        changed,
        missing,
        all_missing: missing && !present,
        str_payload,
    })
}

fn execute_selection_funded(
    source: &Column,
    keep: Keep<'_>,
    replacement: Replacement<'_>,
    replace_nan: bool,
    res: &mut MemoryReservation,
) -> volas_core::Result<Column> {
    const ROLE: &str = "selected column bytes";
    let plan = plan_selection(source, keep, &replacement, replace_nan)?;
    if !plan.changed {
        return Ok(source.clone());
    }
    let rows = source.len();
    let valid = if plan.all_missing {
        volas_core::Validity::missing_prefix(rows, rows)
    } else if plan.missing {
        let count = rows.div_ceil(64);
        let mut words = try_alloc_exact_vec::<u64>(count, res, "validity words")?;
        words.resize(count, 0);
        let mut pred = keep_predicate(source, keep, replace_nan);
        for row in 0..rows {
            let cell = picked_cell(source, &replacement, row, pred(row));
            if !matches!(cell, SelCell::Missing) {
                words[row / 64] |= 1u64 << (row % 64);
            }
        }
        let bytes = (words.capacity() as u128)
            .saturating_mul(std::mem::size_of::<u64>() as u128)
            .min(u64::MAX as u128) as u64;
        let carved = res.carve_retained(bytes, "validity words")?;
        volas_core::Validity::from_words_funded(words, rows, carved)?
    } else {
        volas_core::Validity::dense()
    };

    macro_rules! build_fixed {
        ($variant:ident, $ty:ty, $missing:expr, $map:expr, $ctor:ident) => {{
            let mut out = try_alloc_exact_vec::<$ty>(rows, res, ROLE)?;
            let mut pred = keep_predicate(source, keep, replace_nan);
            for row in 0..rows {
                let cell = picked_cell(source, &replacement, row, pred(row)).cast(plan.target)?;
                let val = match cell {
                    SelCell::$variant(value) => ($map)(value),
                    SelCell::Missing => $missing,
                    _ => unreachable!("selected cell converted to the output dtype"),
                };
                out.push(val);
            }
            let bytes = (out.capacity() as u128)
                .saturating_mul(std::mem::size_of::<$ty>() as u128)
                .min(u64::MAX as u128) as u64;
            let carved = res.carve_retained(bytes, ROLE)?;
            Column::$ctor(volas_core::Buffer::try_from_vec_with_reservation(out, carved)?, valid)?
        }};
    }

    match plan.target {
        DType::F64 => Ok(build_fixed!(Float, f64, 0.0, std::convert::identity, from_f64_buffer)),
        DType::F32 => Ok(build_fixed!(Float32, f32, 0.0, std::convert::identity, from_f32_buffer)),
        DType::Datetime => Ok(build_fixed!(Instant, i64, 0, std::convert::identity, from_datetime_buffer)),
        DType::Bool => Ok(build_fixed!(Bool, bool, false, std::convert::identity, from_bool_buffer)),
        DType::I32 => Ok(build_fixed!(Int, i32, 0, |v: i64| v as i32, from_i32_buffer)),
        DType::I64 => Ok(build_fixed!(Int, i64, 0, std::convert::identity, from_i64_buffer)),
        DType::Utf8 => {
            let payload = usize::try_from(plan.str_payload)
                .map_err(|_| volas_core::budget::capacity_overflow("selected string bytes"))?;
            let off_cap = rows
                .checked_add(1)
                .ok_or_else(|| volas_core::budget::capacity_overflow("string offsets"))?;
            let mut offsets = try_alloc_exact_vec::<i64>(off_cap, res, "string offsets")?;
            let mut data = try_alloc_exact_vec::<u8>(payload, res, "selected string bytes")?;
            offsets.push(0);
            let mut pred = keep_predicate(source, keep, replace_nan);
            for row in 0..rows {
                let text = match picked_cell(source, &replacement, row, pred(row)).cast(DType::Utf8)? {
                    SelCell::Text(value) => value,
                    SelCell::Missing => "",
                    _ => unreachable!("selected string cell"),
                };
                data.extend_from_slice(text.as_bytes());
                let offset = i64::try_from(data.len())
                    .map_err(|_| volas_core::budget::capacity_overflow("string offsets"))?;
                offsets.push(offset);
            }
            let off_bytes = (offsets.capacity() as u128)
                .saturating_mul(std::mem::size_of::<i64>() as u128)
                .min(u64::MAX as u128) as u64;
            let data_bytes = (data.capacity() as u128).min(u64::MAX as u128) as u64;
            let off_res = res.carve_retained(off_bytes, "string offsets")?;
            let data_res = res.carve_retained(data_bytes, "selected string bytes")?;
            let str_buf = volas_core::StrBuffer::try_from_vecs_with_reservations(
                offsets, off_res, data, data_res,
            )?;
            Column::from_str_buffer(str_buf, valid)
        }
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
    let mut budget = MemoryBudget::tracked();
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
