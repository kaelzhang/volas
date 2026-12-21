//! Free helpers backing the Series surface (arith / compare / logical
//! resolution, the typed-scalar fill, slicing, and small constructors).

use volas_core::budget::{try_alloc_exact_vec, MemoryBudget, MemoryReservation};
use volas_core::column::selection::{Keep, Replacement};
use volas_core::ColumnView;

use pyo3::prelude::*;
use pyo3::types::{PyInt, PySlice, PyString};
use volas_core::{ArithOp, BinOp, BoolOp, CmpOp, Column, DType, Index, Operand, Series};

use crate::cell_scalar::CellScalar;
use crate::coerce::pyany_to_column_named_in;
use crate::convert::{borrowed, index_integer, slice_indices};
use crate::errors::pyerr;
use crate::frame_derive::HeldVec;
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

pub(crate) fn slice_series(
    s: &Series, slice: &Bound<'_, PySlice>, budget: &mut MemoryBudget,
) -> PyResult<PySeries> {
    let info = slice_indices(slice, s.len())?;
    select_series_in(s, crate::frame_index::positional_slice(&info), budget)
}

pub(crate) fn select_series_in(
    series: &Series, rows: crate::frame_derive::RowSel, budget: &mut MemoryBudget,
) -> PyResult<PySeries> {
    use crate::frame_derive::RowSel;

    let contiguous = match &rows {
        RowSel::Contiguous(range) => Some((range.start, range.end)),
        RowSel::Stride(stride) => {
            let (start, count, step) = stride.parts();
            (step == 1 || count <= 1).then(|| (start, start.saturating_add(count)))
        }
        RowSel::Positions(_) => None,
    };
    if let Some((start, end)) = contiguous {
        let source = series_frame(series)?;
        let frame = source.slice_rows_funded(start, end, volas_core::SliceMode::ReadOnly, budget)
            .map_err(pyerr)?;
        return series_from_frame(series, &frame);
    }
    if let RowSel::Stride(stride) = &rows {
        let frame = series_frame(series)?.take_data_stride_funded(*stride, budget).map_err(pyerr)?;
        return series_from_frame(series, &frame);
    }
    let positions = rows.checked_positions(budget)?;
    gather_series_in(series, positions.as_slice(), budget)
}

/// Gather the data and index together using the table's row materialization owner.
pub(crate) fn gather_series_in(s: &Series, rows: &[usize], budget: &mut MemoryBudget) -> PyResult<PySeries> {
    let source = series_frame(s)?;
    let gathered = source.take_funded(rows, budget).map_err(pyerr)?;
    series_from_frame(s, &gathered)
}

/// Gather cells from `source` at `positions` (`None` produces NA), funding
/// output buffers directly through AR7 `MemoryReservation` and `Buffer::try_from_vec_with_reservation`.
pub(crate) fn optional_gather_column_in(
    source: &Column,
    positions: impl ExactSizeIterator<Item = Option<usize>> + Clone,
    role: &'static str,
    budget: &mut MemoryBudget,
) -> volas_core::Result<Column> {
    for pos in positions.clone().flatten() {
        if pos >= source.len() {
            return Err(volas_core::VolasError::Index(format!(
                "column gather position {pos} out of bounds for length {}",
                source.len()
            )));
        }
    }
    let rows = positions.len();
    let mut res = budget.try_reserve(0, role)?;

    let has_missing = positions
        .clone()
        .any(|pos| pos.is_none_or(|i| !source.is_valid(i)));
    let validity = if has_missing && rows > 0 {
        let word_count = rows.div_ceil(64);
        let mut words = try_alloc_exact_vec::<u64>(word_count, &mut res, "validity words")?;
        words.resize(word_count, 0);
        for (idx, pos) in positions.clone().enumerate() {
            if let Some(src) = pos {
                if source.is_valid(src) {
                    words[idx / 64] |= 1u64 << (idx % 64);
                }
            }
        }
        let word_bytes = (words.capacity() as u128)
            .saturating_mul(std::mem::size_of::<u64>() as u128)
            .min(u64::MAX as u128) as u64;
        let word_res = res.carve_retained(word_bytes, "validity words")?;
        volas_core::Validity::from_words_funded(words, rows, word_res)?
    } else {
        volas_core::Validity::dense()
    };

    macro_rules! gather_fixed {
        ($src:expr, $ty:ty, $ctor:ident) => {{
            let mut out = try_alloc_exact_vec::<$ty>(rows, &mut res, role)?;
            for pos in positions {
                let value = match pos {
                    Some(i) if source.is_valid(i) => $src[i],
                    _ => Default::default(),
                };
                out.push(value);
            }
            let bytes = (out.capacity() as u128)
                .saturating_mul(std::mem::size_of::<$ty>() as u128)
                .min(u64::MAX as u128) as u64;
            let carved = res.carve_retained(bytes, role)?;
            Column::$ctor(volas_core::Buffer::try_from_vec_with_reservation(out, carved)?, validity)?
        }};
    }

    let column = match source.view() {
        ColumnView::F64(values, _) => gather_fixed!(values, f64, from_f64_buffer),
        ColumnView::F32(values, _) => gather_fixed!(values, f32, from_f32_buffer),
        ColumnView::I64(values, _) => gather_fixed!(values, i64, from_i64_buffer),
        ColumnView::I32(values, _) => gather_fixed!(values, i32, from_i32_buffer),
        ColumnView::Bool(values, _) => gather_fixed!(values, bool, from_bool_buffer),
        ColumnView::Datetime(values, _) => gather_fixed!(values, i64, from_datetime_buffer),
        ColumnView::Str(values, _) => {
            let mut total_bytes = 0usize;
            for i in positions.clone().flatten() {
                if source.is_valid(i) {
                    total_bytes = total_bytes
                        .checked_add(values.get(i).len())
                        .ok_or_else(|| volas_core::VolasError::Overflow("string bytes overflow".into()))?;
                }
            }
            let _ = i64::try_from(total_bytes)
                .map_err(|_| volas_core::VolasError::Overflow("string bytes overflow".into()))?;
            let offset_len = rows
                .checked_add(1)
                .ok_or_else(|| volas_core::VolasError::Overflow("string offsets overflow".into()))?;
            let mut offsets = try_alloc_exact_vec::<i64>(offset_len, &mut res, "string offsets")?;
            let mut data = try_alloc_exact_vec::<u8>(total_bytes, &mut res, role)?;
            offsets.push(0);
            let mut cursor = 0i64;
            for pos in positions {
                if let Some(i) = pos {
                    if source.is_valid(i) {
                        let bytes = values.get(i).as_bytes();
                        data.extend_from_slice(bytes);
                        cursor += bytes.len() as i64;
                    }
                }
                offsets.push(cursor);
            }
            let off_bytes = (offsets.capacity() as u128)
                .saturating_mul(std::mem::size_of::<i64>() as u128)
                .min(u64::MAX as u128) as u64;
            let data_bytes = (data.capacity() as u128).min(u64::MAX as u128) as u64;
            let off_res = res.carve_retained(off_bytes, "string offsets")?;
            let data_res = res.carve_retained(data_bytes, role)?;
            let str_buf = volas_core::StrBuffer::try_from_vecs_with_reservations(
                offsets, off_res, data, data_res,
            )?;
            Column::from_str_buffer(str_buf, validity)?
        }
    };
    Ok(column)
}

fn series_frame(series: &Series) -> PyResult<volas_core::DataFrame> {
    volas_core::DataFrame::new(
        vec![String::new()], vec![series.data().clone()], Some(series.index().as_ref().clone()),
    ).map_err(pyerr)
}

fn series_from_frame(series: &Series, frame: &volas_core::DataFrame) -> PyResult<PySeries> {
    Ok(PySeries {
        inner: Series::new(series.name().map(str::to_owned), frame.columns()[0].clone(), frame.index().clone())
            .map_err(pyerr)?,
    })
}

/// The right-hand operand of a Series arithmetic op: a length-aligned column, or
/// one cell. A Series must share the index; a scalar is one cell of a *type-based* dtype
/// (Python `bool` / `np.bool_` -> bool, `np.int32` -> i32, `int` / other NumPy
/// ints -> i64, `np.float32` -> f32, `float` / other NumPy floats -> f64) so
/// `bool_series + True -> bool`, `int32_series + np.int32(1) -> int32`,
/// `float32_series + np.float32(1) -> float32`, `int_series + 2 -> int64` and
/// `+ 2.0 -> float64`, matching pandas / NumPy promotion. Anything else raises.
fn series_rhs(s: &Series, other: &Bound<'_, PyAny>, budget: &mut MemoryBudget) -> PyResult<Rhs> {
    if let Some(o) = borrowed::<PySeries>(other)? {
        require_aligned(s.index(), o.inner.index())?;
        return Ok(Rhs::Column(o.inner.data().clone()));
    }
    if let Some(values) = array_operand_in(s, other, budget)? {
        return Ok(Rhs::Column(values));
    }
    let mut cell = CellScalar::of(other)?.arithmetic_operand(s.data().dtype())?;
    cell.admit_on(budget, "arithmetic operand").map_err(pyerr)?;
    Ok(Rhs::Cell(cell))
}

/// The right operand of a Series binary operator: a same-length column, or a
/// scalar's one typed cell that every row reads in place.
enum Rhs {
    Column(Column),
    Cell(Column),
}

impl Rhs {
    /// Apply `op` with `left` on the left, or on the right when `swap` (the
    /// reflected `__radd__` etc.).
    fn apply(&self, py: Python<'_>, left: &Column, swap: bool, op: ArithOp, budget: &mut MemoryBudget) -> PyResult<Column> {
        py.detach(|| match self {
            Rhs::Column(rhs) if swap => rhs.arith_funded(Operand::Column(left), op, budget),
            Rhs::Column(rhs) => left.arith_funded(Operand::Column(rhs), op, budget),
            Rhs::Cell(cell) => left.arith_funded(
                Operand::Cell {
                    cell,
                    reflected: swap,
                },
                op,
                budget,
            ),
        })
        .map_err(pyerr)
    }
}

/// An array operand of a Series binary operator (arithmetic, comparison, logic) — a
/// 1-D NumPy array, a list or a tuple — as a column: it has no labels, so it pairs
/// with the series by position and must have its length (a `ValueError` otherwise).
/// `None` for any other operand (a scalar, a 0-d array).
fn array_operand_in(
    s: &Series, other: &Bound<'_, PyAny>, budget: &mut MemoryBudget,
) -> PyResult<Option<Column>> {
    if !crate::array_detect::is_array(other)? {
        return Ok(None);
    }
    let mut values = pyany_to_column_named_in(other, None, None, budget)?;
    values.admit_on(budget, "array operand").map_err(pyerr)?;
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
        let budget = MemoryBudget::tracked();
        a.slice_funded(0, 0, &budget)
            .map_err(pyerr)?
            .require_aligned(&b.slice_funded(0, 0, &budget).map_err(pyerr)?)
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
        inner: Series::new(s.name().map(str::to_owned), data, s.index().clone())
            .map_err(pyerr)?,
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
    series_arith_op(s, other, ArithOp::Bin(op), swap)
}

/// A Series `/` op (always float).
pub(crate) fn series_div(s: &Series, other: &Bound<'_, PyAny>, swap: bool) -> PyResult<PySeries> {
    series_arith_op(s, other, ArithOp::Div, swap)
}

/// A Series `//` op (floor division, dtype-preserving).
pub(crate) fn series_floordiv(
    s: &Series, other: &Bound<'_, PyAny>, swap: bool,
) -> PyResult<PySeries> {
    series_arith_op(s, other, ArithOp::FloorDiv, swap)
}

fn series_arith_op(
    s: &Series, other: &Bound<'_, PyAny>, op: ArithOp, swap: bool,
) -> PyResult<PySeries> {
    let mut budget = MemoryBudget::tracked();
    let rhs = series_rhs(s, other, &mut budget)?;
    col_to_series(s, rhs.apply(other.py(), s.data(), swap, op, &mut budget)?)
}

/// Element-wise comparison -> bool Series (positional), dtype-aware via
/// [`Column::compare`]: `str` / `datetime` / `bool` compare by native value (no f64
/// funnel), numeric exactly (no float64 round trip). Missing slots produce unknown Booleans.
/// The right operand is built to the left column's dtype (a str scalar for a str
/// column, a parsed timestamp for a datetime column, a number for a numeric one).
pub(crate) fn series_cmp(s: &Series, other: &Bound<'_, PyAny>, op: CmpOp) -> PyResult<PySeries> {
    let mut budget = MemoryBudget::tracked();
    col_to_series(s, series_cmp_in(s, other, op, &mut budget)?)
}

pub(crate) fn series_cmp_in(
    s: &Series, other: &Bound<'_, PyAny>, op: CmpOp, budget: &mut MemoryBudget,
) -> PyResult<Column> {
    let py = other.py();
    let data = s.data();
    if let Some(o) = borrowed::<PySeries>(other)? {
        require_aligned(s.index(), o.inner.index())?;
        let rhs = o.inner.data().clone();
        py.detach(|| data.compare_funded(Operand::Column(&rhs), op, budget)).map_err(pyerr)
    } else if let Some(values) = array_operand_in(s, other, budget)? {
        py.detach(|| data.compare_funded(Operand::Column(&values), op, budget)).map_err(pyerr)
    } else {
        CellScalar::of(other)?.compare_column_detached_in(py, data, op, budget)
    }
}

/// Compare a datetime column against a text scalar using [`volas_core::datetime::locate_ns_in_tz`]
/// and [`volas_core::datetime::TextInstant::cmp_target`].
pub(crate) fn compare_datetime_text(
    col: &Column, text: &str, op: CmpOp, budget: &mut MemoryBudget,
) -> PyResult<Column> {
    let Some(instant) = crate::cell_scalar::locate_datetime_operand(text)? else {
        let cell = crate::cell_scalar::na_column(DType::Datetime, 1)?;
        return col
            .compare_funded(Operand::Cell { cell: &cell, reflected: false }, op, budget)
            .map_err(pyerr);
    };
    match instant.cmp_target(op) {
        volas_core::datetime::TextInstantCmp::Exact(cmp_op, ns) => {
            let cell = Column::datetime(vec![ns]).map_err(pyerr)?;
            col.compare_funded(Operand::Cell { cell: &cell, reflected: false }, cmp_op, budget)
                .map_err(pyerr)
        }
        volas_core::datetime::TextInstantCmp::Const(value) => {
            let mut res = budget.try_reserve(0, "comparison result").map_err(pyerr)?;
            let mut values = try_alloc_exact_vec::<bool>(col.len(), &mut res, "comparison result")
                .map_err(pyerr)?;
            values.resize(col.len(), value);
            let bytes = (values.capacity() as u128).min(u64::MAX as u128) as u64;
            let carved = res.carve_retained(bytes, "comparison result").map_err(pyerr)?;
            let buf = volas_core::Buffer::try_from_vec_with_reservation(values, carved)
                .map_err(pyerr)?;
            let mut validity = col.validity().clone();
            validity.admit_on(budget, "comparison result").map_err(pyerr)?;
            Column::from_bool_buffer(buf, validity).map_err(pyerr)
        }
    }
}

/// A one-dimensional boolean selector with its source validity intact.
pub(crate) enum BoolMask {
    Plain(Vec<bool>),
    Column { data: Column, scratch: u128 },
}

impl BoolMask {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Plain(bits) => bits.len(),
            Self::Column { data, .. } => data.len(),
        }
    }

    pub(crate) fn scratch_bytes(&self) -> u128 {
        match self {
            Self::Plain(bits) => bits.capacity() as u128,
            Self::Column { scratch, .. } => *scratch,
        }
    }

    pub(crate) fn write_values(&self) -> PyResult<&[bool]> {
        match self {
            Self::Plain(bits) => Ok(bits),
            Self::Column { data, .. } => {
                let ColumnView::Bool(bits, validity) = data.view() else {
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

    pub(crate) fn positions(&self, writing: bool, budget: &mut MemoryBudget) -> PyResult<HeldVec<usize>> {
        const ROLE: &str = "boolean selection";
        if !writing {
            if let Self::Column { data, scratch } = self {
                let _scratch = crate::frame_budget::reserve_in_budget(budget, data.len(), *scratch, ROLE)?;
                let mut res = budget.try_reserve(0, ROLE).map_err(pyerr)?;
                let raw = data.true_positions_funded(&mut res).map_err(pyerr)?;
                return HeldVec::try_from_reservation(raw, res).map_err(pyerr);
            }
        }
        let bits = self.write_values()?;
        let scratch = self.scratch_bytes();
        let _scratch = crate::frame_budget::reserve_in_budget(budget, bits.len(), scratch, ROLE)?;
        let hits = bits.iter().filter(|&&bit| bit).count();
        let mut res = budget.try_reserve(0, ROLE).map_err(pyerr)?;
        let mut positions = try_alloc_exact_vec::<usize>(hits, &mut res, ROLE).map_err(pyerr)?;
        for (i, &bit) in bits.iter().enumerate() {
            if bit {
                positions.push(i);
            }
        }
        HeldVec::try_from_reservation(positions, res).map_err(pyerr)
    }
}

/// Recognise a boolean-mask key (`s[mask]` / `df[mask] = v`): a boolean Series, a
/// boolean ndarray, or a non-empty `list[bool]`. A DataFrame is never a 1-D
/// selector. Other unrecognized keys fall through to label / position / column handling.
pub(crate) fn bool_mask_key<'a>(
    key: &Bound<'_, PyAny>,
    budget: &mut MemoryBudget,
    labels: impl FnOnce(&mut MemoryBudget) -> PyResult<std::borrow::Cow<'a, Index>>,
) -> PyResult<Option<BoolMask>> {
    if key.is_instance_of::<PyString>() || key.is_instance_of::<PySlice>() {
        return Ok(None);
    }
    if let Some(r) = crate::array_detect::rank(key)? {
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
                require_aligned(labels(budget)?.as_ref(), s.inner.index())?;
                Some(BoolMask::Column { data: s.inner.data().clone(), scratch: 0 })
            }
            _ => None,
        });
    }
    if key.cast::<numpy::PyArray1<bool>>().is_ok() {
        // Resolve a MaskedArray before reading raw ndarray values.
        if let Some(col) = crate::coerce::masked_array_column(key, budget)? {
            return Ok(Some(BoolMask::Column { scratch: col.allocated_bytes(), data: col }));
        }
        use numpy::PyUntypedArrayMethods;
        let len = key.cast::<numpy::PyArray1<bool>>()?.len();
        let _guard = crate::frame_budget::reserve_in_budget(
            budget,
            len,
            len as u128 * size_of::<bool>() as u128,
            "NumPy values",
        )?;
        return Ok(crate::numpy_input::numpy_bools(key)?.map(BoolMask::Plain));
    }
    let values = crate::sequence::probe(crate::sequence::sequence_with_in(
        key, "mask values", budget, |item| {
            Ok(std::ops::ControlFlow::Continue(Some(item.extract::<bool>()?)))
        },
    ))?.flatten();
    match values {
        Some(m) if !m.is_empty() => Ok(Some(BoolMask::Plain(m))),
        _ => Ok(None),
    }
}

mod fill;
pub(crate) use fill::*;
