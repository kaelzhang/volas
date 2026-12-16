//! The cells of a Python list or tuple read into one column: each cell is classified
//! once — an exact builtin (`float`, `int`, `bool`, `str`, `None`) read where it is, any
//! other cell normalized by its own protocol once into a compact admitted hold — the
//! column's layout is decided from what the cells are, and exactly that column is
//! built. No candidate column of another dtype and no row-sized flags exist beside it
//! (only the admitted per-column handle snapshot taken under the GIL).
//!
//! A number that is not a `float` is read by the integer protocol when it has one
//! (`__index__`), else by the float protocol (`__float__`): one call per object, the
//! same order a held sequence's cells and a datetime ingestion read it in, an error its
//! callback raises propagated.

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt, PyString};
use volas_core::numeric::{exact_into, i64_to_f64_exact, ExactConverted, ExactTarget, ExactValue};
use volas_core::{
    BufferKind, Column, DType, FloatNaNMode, TextCastCell, TextCastPrice, Validity, ValiditySpec,
};

use super::{admit_str_column_builder, str_column_bytes, SequenceSnapshot, Utf8Counter};
use crate::array_like::{py_int_range, PyIntRange};
use crate::cell_scalar::{normalize_cell, NormalizedCell};
use crate::errors::pyerr;
use crate::frame_input::Planned;

/// One cell as its column reads it.
#[derive(Clone, Copy, PartialEq)]
enum Class {
    /// `None`, `volas.NA`, `pandas.NA`, a masked scalar.
    Missing,
    /// `NaT`: missing, with the datetime kind's evidence.
    MissingInstant,
    Bool(bool),
    Int(i64),
    /// An integer past int64: no column of its own.
    Wide,
    Float(f64),
    Text,
    Instant(i64),
}

/// What a cell that is no exact builtin was normalized to, once.
enum Held<'py> {
    /// A number, a bool or a missing value its own protocol gave.
    Value(Class),
    /// An integer past int64, kept for a declared float column to read exactly.
    Wide(Bound<'py, PyInt>),
    /// Text: a `str` subclass, or the `str` a 0-d text array holds.
    Text(Bound<'py, PyString>),
}

/// A held cell: its row, the item it was read from (a mutable list is checked to still
/// hold it when the column is built), and what it was normalized to.
struct HeldCell<'py> {
    at: usize,
    item: Bound<'py, PyAny>,
    held: Held<'py>,
}

impl HeldCell<'_> {
    /// The class the cell was normalized to.
    fn class(&self) -> Class {
        match &self.held {
            Held::Value(class) => *class,
            Held::Wide(_) => Class::Wide,
            Held::Text(_) => Class::Text,
        }
    }
}

/// Which classes the cells hold.
#[derive(Clone, Copy, Default)]
struct Seen {
    missing: bool,
    nat: bool,
    nan: bool,
    bools: bool,
    ints: bool,
    wide: bool,
    floats: bool,
    texts: bool,
    instants: bool,
    /// The first integer a float column does not hold exactly.
    inexact: Option<i64>,
}

/// The cells of one sequence, classified once: the column they build, and the hold of
/// the cells no exact builtin is.
pub(crate) struct CellLayout<'py> {
    rows: usize,
    dtype: DType,
    masked: bool,
    /// Whether a float `NaN` is a missing cell (pandas' `object` columns spell one so).
    mode: FloatNaNMode,
    text_bytes: u128,
    held: Vec<HeldCell<'py>>,
}

impl Class {
    /// The class of an exact builtin, read in place; `None` for any other object.
    #[inline]
    fn exact<'py>(
        item: &Bound<'py, PyAny>,
        utf8: &mut Utf8Counter<'py>,
        text: &mut u128,
    ) -> PyResult<Option<Self>> {
        if let Ok(x) = item.cast_exact::<PyFloat>() {
            return Ok(Some(Self::Float(x.value())));
        }
        if let Ok(integer) = item.cast_exact::<PyInt>() {
            return Ok(Some(match py_int_range(integer) {
                PyIntRange::Exact(x) => Self::Int(x),
                PyIntRange::BelowMin | PyIntRange::AboveMax => Self::Wide,
            }));
        }
        if let Ok(flag) = item.cast_exact::<PyBool>() {
            return Ok(Some(Self::Bool(flag.is_true())));
        }
        if let Ok(s) = item.cast_exact::<PyString>() {
            *text = text.saturating_add(utf8.count(s)? as u128);
            return Ok(Some(Self::Text));
        }
        Ok(item.is_none().then_some(Self::Missing))
    }
}

/// Normalize a cell that is no exact builtin by its own protocol, once, via
/// [`normalize_cell`](crate::cell_scalar::normalize_cell).
fn normalize<'py>(
    item: &Bound<'py, PyAny>,
    utf8: &mut Utf8Counter<'py>,
    text: &mut u128,
) -> PyResult<(Class, Held<'py>)> {
    match normalize_cell(item)? {
        NormalizedCell::Missing => Ok((Class::Missing, Held::Value(Class::Missing))),
        NormalizedCell::MissingInstant(_) => {
            Ok((Class::MissingInstant, Held::Value(Class::MissingInstant)))
        }
        NormalizedCell::Bool(flag) => Ok((Class::Bool(flag), Held::Value(Class::Bool(flag)))),
        NormalizedCell::Float(x) => Ok((Class::Float(x), Held::Value(Class::Float(x)))),
        NormalizedCell::Text(s) => {
            *text = text.saturating_add(utf8.count(&s)? as u128);
            Ok((Class::Text, Held::Text(s)))
        }
        NormalizedCell::Instant(value) => {
            let class = Class::Instant(crate::scalar::parse_ts(&value)?);
            Ok((class, Held::Value(class)))
        }
        NormalizedCell::Int(integer) => Ok(match py_int_range(&integer) {
            PyIntRange::Exact(x) => (Class::Int(x), Held::Value(Class::Int(x))),
            PyIntRange::BelowMin | PyIntRange::AboveMax => (Class::Wide, Held::Wide(integer)),
        }),
    }
}

impl Seen {
    fn add(&mut self, class: Class, mode: FloatNaNMode) {
        match class {
            Class::Float(x) if mode.is_na(x) => self.missing = true,
            Class::Missing => self.missing = true,
            Class::MissingInstant => self.nat = true,
            Class::Bool(_) => self.bools = true,
            Class::Int(x) => {
                self.ints = true;
                if self.inexact.is_none() && i64_to_f64_exact(x).is_none() {
                    self.inexact = Some(x);
                }
            }
            Class::Wide => self.wide = true,
            Class::Float(x) if x.is_nan() => self.nan = true,
            Class::Float(_) => self.floats = true,
            Class::Text => self.texts = true,
            Class::Instant(_) => self.instants = true,
        }
    }

    /// The column the cells build, inferred as pandas / NumPy infer a list: datetime
    /// scalars (`NaT` evidence too, any other missing cell among them) a datetime
    /// column; text (missing cells among it) a string column; bools a bool column,
    /// integers (bools among them) an int64 column, any float a float64 column (an
    /// integer it does not hold exactly refused), and no present cell a float64 column
    /// with missing cells stored in its validity bitmap.
    fn select(self) -> PyResult<(DType, bool)> {
        let numbers = self.bools || self.ints || self.floats || self.nan || self.wide;
        let none = self.missing || self.nat;
        let has_datetime = self.instants || self.nat;
        if has_datetime && !(numbers || self.texts) {
            return Ok((DType::Datetime, none));
        }
        if self.nat {
            return Err(pyerr(volas_core::VolasError::DType(
                "a datetime scalar requires a datetime column".into(),
            )));
        }
        if self.wide {
            return Err(crate::coerce::int64_overflow());
        }
        if self.texts || self.instants {
            return if numbers || (self.texts && self.instants) {
                Err(crate::coerce::column_value_error())
            } else {
                Ok((DType::Utf8, none))
            };
        }
        if self.floats || self.nan || !numbers {
            if let Some(x) = self.inexact.filter(|_| self.ints) {
                exact_into(ExactValue::Int(i128::from(x)), ExactTarget::F64).map_err(pyerr)?;
            }
            return Ok((DType::F64, none));
        }
        Ok((if self.ints { DType::I64 } else { DType::Bool }, none))
    }
}

/// Incremental single-pass accumulator for [`CellLayout`], used both by
/// [`CellLayout::read`] and by [`super::held_rows_with_layout`] so pending
/// sequences are classified in the same pass that reads them.
pub(crate) struct CellLayoutAccumulator<'py> {
    rows: usize,
    mode: FloatNaNMode,
    seen: Seen,
    utf8: Utf8Counter<'py>,
    text_bytes: u128,
    held: Vec<HeldCell<'py>>,
}

impl<'py> CellLayoutAccumulator<'py> {
    pub(crate) fn new(mode: FloatNaNMode) -> Self {
        Self {
            rows: 0,
            mode,
            seen: Seen::default(),
            utf8: Utf8Counter::default(),
            text_bytes: 0,
            held: Vec::new(),
        }
    }

    pub(crate) fn push(&mut self, item: &Bound<'py, PyAny>) -> PyResult<()> {
        let at = self.rows;
        self.rows += 1;
        if let Some(class) = Class::exact(item, &mut self.utf8, &mut self.text_bytes)? {
            self.seen.add(class, self.mode);
            return Ok(());
        }
        let (class, normalized) = normalize(item, &mut self.utf8, &mut self.text_bytes)?;
        self.seen.add(class, self.mode);
        if self.held.len() == self.held.capacity() {
            let count = self.held.len() + 1;
            let bytes =
                (count as u128).saturating_mul(2 * std::mem::size_of::<HeldCell<'_>>() as u128);
            volas_core::admit_bytes(count, bytes, "normalized column cells").map_err(pyerr)?;
            volas_core::reserve_row_storage(
                count.max(self.held.capacity()),
                "normalized column cells",
                |n| self.held.try_reserve(n),
            )
            .map_err(pyerr)?;
        }
        self.held.push(HeldCell {
            at,
            item: item.clone(),
            held: normalized,
        });
        Ok(())
    }

    pub(crate) fn finish(self) -> PyResult<CellLayout<'py>> {
        let (dtype, masked) = self.seen.select()?;
        Ok(CellLayout {
            rows: self.rows,
            dtype,
            masked,
            mode: self.mode,
            text_bytes: self.text_bytes,
            held: self.held,
        })
    }
}

fn row_count_changed(expected: usize, actual: usize) -> PyErr {
    crate::errors::val_err(format!("list changed from {expected} to {actual} rows after admission"))
}

impl<'py> CellLayout<'py> {
    /// Classify a snapshotted slice of cells, each once, and decide their column.
    pub(crate) fn read_slice(cells: &[Bound<'py, PyAny>], mode: FloatNaNMode) -> PyResult<Self> {
        let (seen, text_bytes, held) = classify(cells, mode)?;
        let (dtype, masked) = seen.select()?;
        Ok(Self {
            rows: cells.len(),
            dtype,
            masked,
            mode,
            text_bytes,
            held,
        })
    }

    /// Classify a [`SequenceSnapshot`] and verify any mutable source list did not change length.
    pub(crate) fn read_snapshot(snap: &SequenceSnapshot<'py>, mode: FloatNaNMode) -> PyResult<Self> {
        let layout = Self::read_slice(snap.as_slice(), mode)?;
        snap.check_source_unchanged()?;
        Ok(layout)
    }

    /// Number of rows classified.
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// Whether a cell of `class` is missing in the column.
    fn is_missing(&self, class: Class) -> bool {
        matches!(class, Class::Missing | Class::MissingInstant)
            || matches!(class, Class::Float(x) if self.mode.is_na(x))
    }

    /// The dtype of the column the cells build.
    pub(crate) fn dtype(&self) -> DType {
        self.dtype
    }

    /// The exact bytes the column built from the cells retains.
    pub(crate) fn column_bytes(&self) -> u128 {
        match self.dtype {
            DType::Utf8 => str_column_bytes(self.rows, self.text_bytes, self.masked),
            dtype => {
                let validity = if self.masked && self.rows > 0 {
                    ValiditySpec::Bitmap { rows: self.rows }
                } else {
                    ValiditySpec::None
                };
                BufferKind::FixedColumn {
                    dtype,
                    rows: self.rows,
                    spare: 0,
                    validity,
                }
                .bytes()
            }
        }
    }

    /// The bytes the hold of normalized cells takes until the column is built.
    pub(crate) fn held_bytes(&self) -> u128 {
        (self.held.capacity() as u128).saturating_mul(std::mem::size_of::<HeldCell<'_>>() as u128)
    }

    /// The exact text a cast of the column to `str` writes, read from the cells and the
    /// hold. Cells changed since they were read keep the cast's upper bound.
    pub(crate) fn text_price(
        &self,
        cells: &[Bound<'py, PyAny>],
    ) -> PyResult<Option<TextCastPrice>> {
        if self.dtype == DType::Utf8 {
            return Ok(None);
        }
        if cells.len() != self.rows {
            return Err(row_count_changed(self.rows, cells.len()));
        }
        let dtype = self.dtype;
        let mut outcome: PyResult<bool> = Ok(true);
        let text = volas_core::text_cast_price(self.values(cells).map_while(|value| match value {
            Ok(Some(class)) if self.is_missing(class) => Some(TextCastCell::Missing),
            Ok(Some(class)) => match (dtype, class) {
                (DType::Bool, Class::Bool(b)) => Some(TextCastCell::Bool(b)),
                (DType::I64, Class::Bool(b)) => Some(TextCastCell::I64(i64::from(b))),
                (DType::I64, Class::Int(x)) => Some(TextCastCell::I64(x)),
                (DType::F64, Class::Bool(b)) => Some(TextCastCell::F64(f64::from(u8::from(b)))),
                (DType::F64, Class::Int(x)) => Some(TextCastCell::F64(x as f64)),
                (DType::F64, Class::Float(x)) => Some(TextCastCell::F64(x)),
                (DType::Datetime, Class::Instant(ns)) => Some(TextCastCell::Datetime(ns)),
                _ => {
                    outcome = Ok(false);
                    None
                }
            },
            Ok(None) => {
                outcome = Ok(false);
                None
            }
            Err(error) => {
                outcome = Err(error);
                None
            }
        }));
        Ok(outcome?.then_some(text))
    }

    /// Each cell's class, row by row: an exact builtin read again where it is, a held
    /// cell as it was normalized; `None` for a cell that is not what was classified (a
    /// held row no longer holding its item, or another object in place of a builtin).
    fn values<'a>(
        &'a self,
        cells: &'a [Bound<'py, PyAny>],
    ) -> impl Iterator<Item = PyResult<Option<Class>>> + use<'a, 'py> {
        let mut held = self.held.iter().peekable();
        let (mut utf8, mut ignored) = (Utf8Counter::default(), 0u128);
        cells.iter().enumerate().map(move |(at, item)| {
            if let Some(cell) = held.next_if(|cell| cell.at == at) {
                return Ok(cell.item.is(item).then(|| cell.class()));
            }
            // only exact builtins are read in place: anything else here was not planned
            Class::exact(item, &mut utf8, &mut ignored)
        })
    }

    /// Build the column from a [`SequenceSnapshot`], validating snapshot length and
    /// verifying any mutable source list did not change length across callbacks.
    pub(crate) fn build_snapshot(
        &self,
        snap: &SequenceSnapshot<'py>,
        planned: Planned,
    ) -> PyResult<Column> {
        let col = self.build_slice(snap.as_slice(), planned)?;
        snap.check_source_unchanged()?;
        Ok(col)
    }

    /// Build the column the cells were classified to from a snapshotted slice, admitting
    /// a string column against the `planned` source's priced bytes. Cells of a mutable
    /// list replaced in place since classification are re-classified against the snapshot.
    pub(crate) fn build_slice(
        &self,
        cells: &[Bound<'py, PyAny>],
        planned: Planned,
    ) -> PyResult<Column> {
        if cells.len() != self.rows {
            return Err(row_count_changed(self.rows, cells.len()));
        }
        if let Some(planned) = planned {
            planned.admit_cells(self.rows, self.column_bytes(), self.held_bytes())?;
        }
        if let Some(col) = self.build_planned(cells, planned)? {
            return Ok(col);
        }
        let changed = Self::read_slice(cells, self.mode)?;
        if let Some(planned) = planned {
            let held = planned.budget().held.saturating_add(changed.held_bytes());
            planned.admit_cells(changed.rows, changed.column_bytes(), held)?;
        }
        changed
            .build_planned(cells, planned)?
            .ok_or_else(crate::coerce::column_value_error)
    }

    /// [`build_slice`](Self::build_slice) by the classification made; `None` once a cell is
    /// not what it was classified as.
    fn build_planned(
        &self,
        cells: &[Bound<'py, PyAny>],
        planned: Planned,
    ) -> PyResult<Option<Column>> {
        let n = self.rows;
        if cells.len() != n {
            return Err(row_count_changed(n, cells.len()));
        }
        let valid = || -> PyResult<Option<Validity>> {
            if !self.masked {
                return Ok(Some(Validity::dense()));
            }
            let mut outcome: PyResult<bool> = Ok(true);
            let validity = Validity::from_valid_iter(
                n,
                self.values(cells).map(|value| match value {
                    Ok(Some(class)) => !self.is_missing(class),
                    Ok(None) => {
                        outcome = Ok(false);
                        false
                    }
                    Err(error) => {
                        outcome = Err(error);
                        false
                    }
                }),
            )
            .map_err(pyerr)?;
            Ok(outcome?.then_some(validity))
        };
        match self.dtype {
            DType::Utf8 => self.build_text(cells, planned),
            DType::Datetime => {
                let mut out =
                    volas_core::reserve_rows::<i64>(n, "datetime values").map_err(pyerr)?;
                for value in self.values(cells) {
                    if out.len() >= n {
                        return Err(row_count_changed(n, out.len() + 1));
                    }
                    out.push(match value? {
                        Some(Class::Instant(ns)) => ns,
                        Some(class) if self.masked && self.is_missing(class) => 0,
                        _ => return Ok(None),
                    });
                }
                if out.len() != n {
                    return Err(row_count_changed(n, out.len()));
                }
                let Some(validity) = valid()? else {
                    return Ok(None);
                };
                Column::datetime_with(out, validity)
                    .map(Some)
                    .map_err(pyerr)
            }
            DType::Bool => {
                let mut out = volas_core::reserve_rows::<bool>(n, "bool values").map_err(pyerr)?;
                for value in self.values(cells) {
                    if out.len() >= n {
                        return Err(row_count_changed(n, out.len() + 1));
                    }
                    out.push(match value? {
                        Some(class) if self.masked && self.is_missing(class) => false,
                        Some(Class::Bool(b)) => b,
                        _ => return Ok(None),
                    });
                }
                if out.len() != n {
                    return Err(row_count_changed(n, out.len()));
                }
                if !self.masked {
                    return Ok(Some(Column::bool(out)));
                }
                let Some(validity) = valid()? else {
                    return Ok(None);
                };
                Column::from_bool_buffer(volas_core::Buffer::from_vec(out), validity)
                    .map(Some)
                    .map_err(pyerr)
            }
            DType::I64 => {
                let mut out = volas_core::reserve_rows::<i64>(n, "int64 values").map_err(pyerr)?;
                for value in self.values(cells) {
                    if out.len() >= n {
                        return Err(row_count_changed(n, out.len() + 1));
                    }
                    out.push(match value? {
                        Some(class) if self.masked && self.is_missing(class) => 0,
                        Some(Class::Int(x)) => x,
                        Some(Class::Bool(b)) => i64::from(b),
                        _ => return Ok(None),
                    });
                }
                if out.len() != n {
                    return Err(row_count_changed(n, out.len()));
                }
                if !self.masked {
                    return Ok(Some(Column::i64(out)));
                }
                let Some(validity) = valid()? else {
                    return Ok(None);
                };
                Column::from_i64_buffer(volas_core::Buffer::from_vec(out), validity)
                    .map(Some)
                    .map_err(pyerr)
            }
            DType::F64 | DType::F32 | DType::I32 => {
                let mut out =
                    volas_core::reserve_rows::<f64>(n, "float64 values").map_err(pyerr)?;
                for value in self.values(cells) {
                    if out.len() >= n {
                        return Err(row_count_changed(n, out.len() + 1));
                    }
                    out.push(match value? {
                        Some(class) if self.masked && self.is_missing(class) => 0.0,
                        Some(Class::Float(x)) => x,
                        Some(Class::Int(x)) => match i64_to_f64_exact(x) {
                            Some(x) => x,
                            None => return Ok(None),
                        },
                        Some(Class::Bool(b)) => f64::from(u8::from(b)),
                        _ => return Ok(None),
                    });
                }
                if out.len() != n {
                    return Err(row_count_changed(n, out.len()));
                }
                let Some(validity) = valid()? else {
                    return Ok(None);
                };
                Column::f64_with(out, validity).map(Some).map_err(pyerr)
            }
        }
    }

    /// The text of the cell `item` at row `at` (`held` the hold, consumed in row order):
    /// `Some(None)` for a missing cell (a float `NaN` too), `None` for a cell that is not
    /// what was classified.
    fn text_of(
        &self,
        item: &Bound<'py, PyAny>,
        at: usize,
        held: &mut std::iter::Peekable<std::slice::Iter<'_, HeldCell<'py>>>,
    ) -> Option<Option<Bound<'py, PyString>>> {
        match held.next_if(|cell| cell.at == at) {
            Some(cell) if !cell.item.is(item) => None,
            Some(HeldCell {
                held: Held::Text(s),
                ..
            }) => Some(Some(s.clone())),
            Some(cell) => match cell.class() {
                Class::Missing | Class::MissingInstant => Some(None),
                Class::Float(x) if self.mode.is_na(x) => Some(None),
                _ => None,
            },
            None if item.is_none()
                || item
                    .cast_exact::<PyFloat>()
                    .is_ok_and(|x| self.mode.is_na(x.value())) =>
            {
                Some(None)
            }
            None => item.cast_exact::<PyString>().ok().map(|s| Some(s.clone())),
        }
    }

    /// A string column: its text counted again (a mutable list's cells may have
    /// changed), admitted against the priced bytes, then copied once.
    fn build_text(
        &self,
        cells: &[Bound<'py, PyAny>],
        planned: Planned,
    ) -> PyResult<Option<Column>> {
        if cells.len() != self.rows {
            return Err(row_count_changed(self.rows, cells.len()));
        }
        let (mut data, mut nulls, mut utf8) = (0u128, false, Utf8Counter::default());
        let mut held = self.held.iter().peekable();
        for (at, item) in cells.iter().enumerate() {
            match self.text_of(item, at, &mut held) {
                Some(Some(s)) => data = data.saturating_add(utf8.count(&s)? as u128),
                Some(None) => nulls = true,
                None => return Ok(None),
            }
        }
        let mut builder = admit_str_column_builder(
            self.rows, data, nulls, planned, &volas_core::MemoryBudget::host_default(),
        )?;
        let mut held = self.held.iter().peekable();
        for (at, item) in cells.iter().enumerate() {
            match self.text_of(item, at, &mut held) {
                Some(Some(s)) => builder.push(s.to_str()?),
                Some(None) => builder.push(""),
                None => return Ok(None),
            }
        }
        let validity = if nulls {
            let mut held = self.held.iter().peekable();
            let mut changed = false;
            let validity = Validity::from_valid_iter(
                self.rows,
                cells
                    .iter()
                    .enumerate()
                    .map(|(at, item)| match self.text_of(item, at, &mut held) {
                        Some(text) => text.is_some(),
                        None => {
                            changed = true;
                            false
                        }
                    }),
            )
            .map_err(pyerr)?;
            if changed {
                return Ok(None);
            }
            validity
        } else {
            Validity::dense()
        };
        Column::from_str_buffer(builder.finish(), validity)
            .map(Some)
            .map_err(pyerr)
    }
}

/// Classify every cell once: an exact builtin in place, any other normalized into the
/// hold, admitted against the host's memory as it grows.
fn classify<'py>(
    cells: &[Bound<'py, PyAny>],
    mode: FloatNaNMode,
) -> PyResult<(Seen, u128, Vec<HeldCell<'py>>)> {
    let mut builder = CellLayoutAccumulator::new(mode);
    for item in cells {
        builder.push(item)?;
    }
    Ok((builder.seen, builder.text_bytes, builder.held))
}

/// The snapshotted `cells` read as values of the declared `dtype` (int64, float64, bool or
/// str), each by the scalar intake's rules. A string column is admitted against the
/// `planned` source's bytes.
pub(crate) fn declared_column<'py>(
    cells: &[Bound<'py, PyAny>],
    dtype: DType,
    planned: Planned,
) -> PyResult<Column> {
    let rows = cells.len();
    let mode = planned.map_or(FloatNaNMode::Preserve, |source| source.mode());
    let (seen, text_bytes, held) = classify(cells, mode)?;
    let refuse = |found: &str| {
        let err =
            volas_core::VolasError::DType(format!("declared {dtype} values cannot hold {found}"))
                .with_optional_column(planned.and_then(|source| source.column_name()));
        pyerr(err)
    };
    let found = if seen.texts {
        Some("text")
    } else if seen.instants || seen.nat {
        Some("a datetime")
    } else {
        None
    };
    let layout = CellLayout {
        rows,
        dtype,
        masked: seen.missing || seen.nat,
        mode,
        text_bytes,
        held,
    };
    if let Some(planned) = planned {
        planned.admit_cells(rows, layout.column_bytes(), layout.held_bytes())?;
    }
    match dtype {
        DType::Utf8
            if seen.bools
                || seen.ints
                || seen.floats
                || seen.nan
                || seen.wide
                || seen.instants
                || seen.nat =>
        {
            Err(refuse(if seen.instants || seen.nat {
                "a datetime"
            } else if seen.bools {
                "a bool"
            } else {
                "a number"
            }))
        }
        DType::Utf8 => layout
            .build_text(cells, planned)?
            .ok_or_else(crate::coerce::column_value_error),
        DType::I64 | DType::F64 | DType::Bool => match found {
            Some(found) => Err(refuse(found)),
            None if dtype == DType::Bool && (seen.ints || seen.floats || seen.nan || seen.wide) => {
                Err(refuse("a number"))
            }
            None => layout.build_declared_numbers(cells),
        },
        DType::I32 | DType::F32 | DType::Datetime => {
            unreachable!("a declared item read is int64, float64, bool or str")
        } // LCOV_EXCL_LINE
    }
}

/// The values of a declared numeric or bool column, before its validity is known.
enum Declared {
    Floats(Vec<f64>),
    Ints(volas_core::Buffer<i64>),
    Flags(volas_core::Buffer<bool>),
}

impl Declared {
    fn into_column(self, validity: Validity) -> PyResult<Column> {
        match self {
            Self::Floats(values) => Column::f64_with(values, validity),
            Self::Ints(values) => Column::from_i64_buffer(values, validity),
            Self::Flags(values) => Column::from_bool_buffer(values, validity),
        }
        .map_err(pyerr)
    }
}

impl<'py> CellLayout<'py> {
    /// The declared numeric or bool column, each present cell converted by the lossless
    /// rule, each missing one missing.
    fn build_declared_numbers(
        &self,
        cells: &[Bound<'py, PyAny>],
    ) -> PyResult<Column> {
        let n = self.rows;
        if cells.len() != n {
            return Err(row_count_changed(n, cells.len()));
        }
        let mut held = self.held.iter().peekable();
        let values = match self.dtype {
            DType::F64 => {
                let mut out =
                    volas_core::reserve_rows::<f64>(n, "float64 values").map_err(pyerr)?;
                for (at, item) in cells.iter().enumerate() {
                    let cell = held.next_if(|cell| cell.at == at);
                    out.push(match class_of(cell, item)? {
                        class if self.is_missing(class) => 0.0,
                        Class::Float(x) => x,
                        Class::Bool(b) => f64::from(u8::from(b)),
                        Class::Int(x) => {
                            exact_into(ExactValue::Int(i128::from(x)), ExactTarget::F64)
                                .map(ExactConverted::as_f64)
                                .map_err(pyerr)?
                        }
                        Class::Wide => crate::cell_scalar::wide_integer_as_float(
                            &held_wide(cell, item)?,
                            DType::F64,
                        )?,
                        Class::Text
                        | Class::Instant(_)
                        | Class::Missing
                        | Class::MissingInstant => {
                            return Err(crate::coerce::column_value_error());
                        }
                    });
                }
                Declared::Floats(out)
            }
            DType::I64 => {
                let mut out = volas_core::reserve_rows::<i64>(n, "int64 values").map_err(pyerr)?;
                for (at, item) in cells.iter().enumerate() {
                    let cell = held.next_if(|cell| cell.at == at);
                    out.push(match class_of(cell, item)? {
                        class if self.is_missing(class) => 0,
                        Class::Int(x) => x,
                        Class::Bool(b) => i64::from(b),
                        Class::Float(x) => exact_into(ExactValue::Float(x), ExactTarget::I64)
                            .map(ExactConverted::as_i64)
                            .map_err(pyerr)?,
                        Class::Wide => {
                            let wide = held_wide(cell, item)?;
                            return Err(pyerr(volas_core::numeric::exact_wide_int_overflow(
                                ExactTarget::I64,
                                &wide,
                            )));
                        }
                        Class::Text
                        | Class::Instant(_)
                        | Class::Missing
                        | Class::MissingInstant => {
                            return Err(crate::coerce::column_value_error());
                        }
                    });
                }
                Declared::Ints(volas_core::Buffer::from_vec(out))
            }
            DType::Bool | DType::F32 | DType::I32 | DType::Utf8 | DType::Datetime => {
                let mut out = volas_core::reserve_rows::<bool>(n, "bool values").map_err(pyerr)?;
                for (at, item) in cells.iter().enumerate() {
                    let cell = held.next_if(|cell| cell.at == at);
                    out.push(match class_of(cell, item)? {
                        class if self.is_missing(class) => false,
                        Class::Bool(b) => b,
                        _ => return Err(crate::coerce::column_value_error()),
                    });
                }
                Declared::Flags(volas_core::Buffer::from_vec(out))
            }
        };
        if !self.masked {
            return values.into_column(Validity::dense());
        }
        // the missing rows, read again where they are: no row-sized flags beside the values
        let mut held = self.held.iter().peekable();
        let mut error = None;
        let validity = Validity::from_valid_iter(
            n,
            cells.iter().enumerate().map(|(at, item)| {
                match class_of(held.next_if(|cell| cell.at == at), item) {
                    Ok(class) => !self.is_missing(class),
                    Err(e) => {
                        error.get_or_insert(e);
                        false
                    }
                }
            }),
        )
        .map_err(pyerr)?;
        match error {
            Some(error) => Err(error),
            None => values.into_column(validity),
        }
    }
}

/// The class of the cell `item` at a row: what it was normalized to when it is held,
/// else the exact builtin it is.
fn class_of<'py>(cell: Option<&HeldCell<'py>>, item: &Bound<'py, PyAny>) -> PyResult<Class> {
    match cell {
        Some(cell) if !cell.item.is(item) => Err(crate::coerce::column_value_error()),
        Some(cell) => Ok(cell.class()),
        None => Class::exact(item, &mut Utf8Counter::default(), &mut 0)?
            .ok_or_else(crate::coerce::column_value_error),
    }
}

/// The integer past int64 a held cell (or the exact `int` `item`) holds.
fn held_wide<'py>(
    cell: Option<&HeldCell<'py>>,
    item: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyInt>> {
    match cell {
        Some(HeldCell {
            held: Held::Wide(wide),
            ..
        }) => Ok(wide.clone()),
        _ => Ok(item.cast::<PyInt>()?.clone()),
    }
}
