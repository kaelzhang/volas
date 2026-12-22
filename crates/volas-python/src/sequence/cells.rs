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
use volas_core::budget::{
    capacity_overflow, try_alloc_exact_vec, try_push_exact_vec, FundedStrBuilder, MemoryBudget,
    MemoryReservation,
};
use volas_core::numeric::{exact_into, i64_to_f64_exact, ExactConverted, ExactTarget, ExactValue};
use volas_core::{Buffer, Column, DType, FloatNaNMode, Validity};

use super::{str_column_bytes, SequenceSnapshot, Utf8Counter};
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
/// Field order is load-bearing (AR7 §5.2): `held` drops strictly before `_held_res`.
pub(crate) struct CellLayout<'py> {
    rows: usize,
    dtype: DType,
    masked: bool,
    /// Whether a float `NaN` is a missing cell (pandas' `object` columns spell one so).
    mode: FloatNaNMode,
    text_bytes: u128,
    held: Vec<HeldCell<'py>>,
    _held_res: MemoryReservation,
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

    /// The column the cells build, inferred as pandas / NumPy infer a list.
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
/// [`CellLayout::read_slice_in`] and by [`super::held_rows_with_layout`] so pending
/// sequences are classified in the same pass that reads them.
/// Field order is load-bearing (AR7 §5.2): `held` drops strictly before `res`.
pub(crate) struct CellLayoutAccumulator<'py> {
    rows: usize,
    mode: FloatNaNMode,
    seen: Seen,
    utf8: Utf8Counter<'py>,
    text_bytes: u128,
    held: Vec<HeldCell<'py>>,
    res: MemoryReservation,
}

impl<'py> CellLayoutAccumulator<'py> {
    pub(crate) fn new_in(mode: FloatNaNMode, budget: &MemoryBudget) -> PyResult<Self> {
        let res = budget
            .try_reserve(0, "normalized column cells")
            .map_err(pyerr)?;
        Ok(Self {
            rows: 0,
            mode,
            seen: Seen::default(),
            utf8: Utf8Counter::default(),
            text_bytes: 0,
            held: Vec::new(),
            res,
        })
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
        try_push_exact_vec(
            &mut self.held,
            HeldCell {
                at,
                item: item.clone(),
                held: normalized,
            },
            &mut self.res,
            "normalized column cells",
        )
        .map_err(pyerr)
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
            _held_res: self.res,
        })
    }
}

fn row_count_changed(expected: usize, actual: usize) -> PyErr {
    crate::errors::val_err(format!(
        "list changed from {expected} to {actual} rows after admission"
    ))
}

fn alloc_validity_words(
    rows: usize,
    masked: bool,
    res: &mut MemoryReservation,
) -> PyResult<Option<Vec<u64>>> {
    if !masked || rows == 0 {
        return Ok(None);
    }
    let word_count = rows.div_ceil(64);
    let mut words = try_alloc_exact_vec::<u64>(word_count, res, "validity words").map_err(pyerr)?;
    words.resize(word_count, 0);
    Ok(Some(words))
}

fn finish_validity_words(
    words: Option<Vec<u64>>,
    rows: usize,
    res: &mut MemoryReservation,
) -> PyResult<Validity> {
    let Some(words) = words else {
        return Ok(Validity::dense());
    };
    let bytes = (words.capacity() as u128).saturating_mul(8);
    let carved = res
        .carve_retained(bytes.min(u64::MAX as u128) as u64, "validity words")
        .map_err(pyerr)?;
    Validity::from_words_funded(words, rows, carved).map_err(pyerr)
}

fn finish_vec_carved<T: volas_core::Element>(
    out: Vec<T>,
    res: &mut MemoryReservation,
    role: &'static str,
) -> PyResult<Buffer<T>> {
    let bytes = (out.capacity() as u128).saturating_mul(std::mem::size_of::<T>() as u128);
    let carved = res
        .carve_retained(bytes.min(u64::MAX as u128) as u64, role)
        .map_err(pyerr)?;
    Buffer::try_from_vec_with_reservation(out, carved).map_err(pyerr)
}

fn shrink_back(res: &mut MemoryReservation, before_logical: u64) {
    let cur = res.logical_bytes();
    if cur > before_logical {
        res.shrink(cur - before_logical);
    }
}

impl<'py> CellLayout<'py> {
    /// Classify a snapshotted slice of cells, each once, and decide their column.
    pub(crate) fn read_slice_in(
        cells: &[Bound<'py, PyAny>],
        mode: FloatNaNMode,
        budget: &MemoryBudget,
    ) -> PyResult<Self> {
        let (seen, text_bytes, held, res) = classify(cells, mode, budget)?;
        let (dtype, masked) = seen.select()?;
        Ok(Self {
            rows: cells.len(),
            dtype,
            masked,
            mode,
            text_bytes,
            held,
            _held_res: res,
        })
    }

    /// Classify a [`SequenceSnapshot`] and verify any mutable source list did not change length.
    pub(crate) fn read_snapshot_in(
        snap: &SequenceSnapshot<'py>,
        mode: FloatNaNMode,
        budget: &MemoryBudget,
    ) -> PyResult<Self> {
        let layout = Self::read_slice_in(snap.as_slice(), mode, budget)?;
        snap.check_source_unchanged()?;
        Ok(layout)
    }

    /// Live bytes reserved on `budget` for normalized non-builtin cells.
    pub(crate) fn live_reserved_bytes(&self, budget: &MemoryBudget) -> u64 {
        if self._held_res.ledger_id() == Some(budget.ledger_id()) {
            self._held_res.held_bytes()
        } else {
            0
        }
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
            dtype => crate::frame_input::fixed_bytes(dtype, self.rows, self.masked && self.rows > 0),
        }
    }

    /// The bytes the hold of normalized cells takes until the column is built.
    pub(crate) fn held_bytes(&self) -> u128 {
        (self.held.capacity() as u128).saturating_mul(std::mem::size_of::<HeldCell<'_>>() as u128)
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

    /// Build the column from a [`SequenceSnapshot`] directly on `res`, validating
    /// snapshot length and verifying any mutable source list did not change length.
    pub(crate) fn build_snapshot_in(
        &self,
        snap: &SequenceSnapshot<'py>,
        planned: Planned,
        res: &mut MemoryReservation,
    ) -> PyResult<Column> {
        let col = self.build_slice_in(snap.as_slice(), planned, res)?;
        snap.check_source_unchanged()?;
        Ok(col)
    }

    /// Build the column the cells were classified to from a snapshotted slice on `res`,
    /// carving exact retained holds into the output column.
    pub(crate) fn build_slice_in(
        &self,
        cells: &[Bound<'py, PyAny>],
        planned: Planned,
        res: &mut MemoryReservation,
    ) -> PyResult<Column> {
        if cells.len() != self.rows {
            return Err(row_count_changed(self.rows, cells.len()));
        }
        if let Some(planned) = planned {
            planned.check_text_price(self.rows, self.column_bytes())?;
        }
        if let Some(col) = self.build_planned(cells, planned, res)? {
            return Ok(col);
        }
        let budget = match res.budget() {
            Some(budget) => budget,
            None => match planned {
                Some(planned) => planned.open_budget()?,
                None => crate::try_tracked()?,
            },
        };
        let changed = Self::read_slice_in(cells, self.mode, &budget)?;
        if let Some(planned) = planned {
            planned.check_text_price(changed.rows, changed.column_bytes())?;
        }
        changed
            .build_planned(cells, planned, res)?
            .ok_or_else(crate::coerce::column_value_error)
    }

    /// [`build_slice_in`](Self::build_slice_in) by the classification made; `None` once a
    /// cell is not what it was classified as.
    fn build_planned(
        &self,
        cells: &[Bound<'py, PyAny>],
        planned: Planned,
        res: &mut MemoryReservation,
    ) -> PyResult<Option<Column>> {
        let n = self.rows;
        if cells.len() != n {
            return Err(row_count_changed(n, cells.len()));
        }
        if self.dtype == DType::Utf8 {
            return self.build_text(cells, planned, res);
        }
        let before = res.logical_bytes();
        // Allocate both values and validity words on `res` BEFORE carving either hold
        // so no rounding slack is ever trapped on an early buffer.
        let mut words = alloc_validity_words(n, self.masked, res)?;
        let mark_valid = |words: &mut Option<Vec<u64>>, at: usize| {
            if let Some(w) = words.as_mut() {
                w[at / 64] |= 1u64 << (at % 64);
            }
        };
        match self.dtype {
            DType::Datetime => {
                let mut out = match try_alloc_exact_vec::<i64>(n, res, "datetime values") {
                    Ok(v) => v,
                    Err(err) => {
                        drop(words);
                        shrink_back(res, before);
                        return Err(pyerr(err));
                    }
                };
                for (at, value) in self.values(cells).enumerate() {
                    if out.len() >= n {
                        let actual = out.len() + 1;
                        drop(out);
                        drop(words);
                        shrink_back(res, before);
                        return Err(row_count_changed(n, actual));
                    }
                    let v = match value {
                        Ok(Some(Class::Instant(ns))) => {
                            mark_valid(&mut words, at);
                            ns
                        }
                        Ok(Some(class)) if self.masked && self.is_missing(class) => 0,
                        Ok(_) => {
                            drop(out);
                            drop(words);
                            shrink_back(res, before);
                            return Ok(None);
                        }
                        Err(err) => {
                            drop(out);
                            drop(words);
                            shrink_back(res, before);
                            return Err(err);
                        }
                    };
                    out.push(v);
                }
                if out.len() != n {
                    let actual = out.len();
                    drop(out);
                    drop(words);
                    shrink_back(res, before);
                    return Err(row_count_changed(n, actual));
                }
                let validity = finish_validity_words(words, n, res)?;
                let buf = finish_vec_carved(out, res, "datetime values")?;
                Column::from_datetime_buffer(buf, validity).map(Some).map_err(pyerr)
            }
            DType::Bool => {
                let mut out = match try_alloc_exact_vec::<bool>(n, res, "bool values") {
                    Ok(v) => v,
                    Err(err) => {
                        drop(words);
                        shrink_back(res, before);
                        return Err(pyerr(err));
                    }
                };
                for (at, value) in self.values(cells).enumerate() {
                    if out.len() >= n {
                        let actual = out.len() + 1;
                        drop(out);
                        drop(words);
                        shrink_back(res, before);
                        return Err(row_count_changed(n, actual));
                    }
                    let v = match value {
                        Ok(Some(class)) if self.masked && self.is_missing(class) => false,
                        Ok(Some(Class::Bool(b))) => {
                            mark_valid(&mut words, at);
                            b
                        }
                        Ok(_) => {
                            drop(out);
                            drop(words);
                            shrink_back(res, before);
                            return Ok(None);
                        }
                        Err(err) => {
                            drop(out);
                            drop(words);
                            shrink_back(res, before);
                            return Err(err);
                        }
                    };
                    out.push(v);
                }
                if out.len() != n {
                    let actual = out.len();
                    drop(out);
                    drop(words);
                    shrink_back(res, before);
                    return Err(row_count_changed(n, actual));
                }
                let validity = finish_validity_words(words, n, res)?;
                let buf = finish_vec_carved(out, res, "bool values")?;
                Column::from_bool_buffer(buf, validity).map(Some).map_err(pyerr)
            }
            DType::I64 => {
                let mut out = match try_alloc_exact_vec::<i64>(n, res, "int64 values") {
                    Ok(v) => v,
                    Err(err) => {
                        drop(words);
                        shrink_back(res, before);
                        return Err(pyerr(err));
                    }
                };
                for (at, value) in self.values(cells).enumerate() {
                    if out.len() >= n {
                        let actual = out.len() + 1;
                        drop(out);
                        drop(words);
                        shrink_back(res, before);
                        return Err(row_count_changed(n, actual));
                    }
                    let v = match value {
                        Ok(Some(class)) if self.masked && self.is_missing(class) => 0,
                        Ok(Some(Class::Int(x))) => {
                            mark_valid(&mut words, at);
                            x
                        }
                        Ok(Some(Class::Bool(b))) => {
                            mark_valid(&mut words, at);
                            i64::from(b)
                        }
                        Ok(_) => {
                            drop(out);
                            drop(words);
                            shrink_back(res, before);
                            return Ok(None);
                        }
                        Err(err) => {
                            drop(out);
                            drop(words);
                            shrink_back(res, before);
                            return Err(err);
                        }
                    };
                    out.push(v);
                }
                if out.len() != n {
                    let actual = out.len();
                    drop(out);
                    drop(words);
                    shrink_back(res, before);
                    return Err(row_count_changed(n, actual));
                }
                let validity = finish_validity_words(words, n, res)?;
                let buf = finish_vec_carved(out, res, "int64 values")?;
                Column::from_i64_buffer(buf, validity).map(Some).map_err(pyerr)
            }
            DType::F64 | DType::F32 | DType::I32 => {
                let mut out = match try_alloc_exact_vec::<f64>(n, res, "float64 values") {
                    Ok(v) => v,
                    Err(err) => {
                        drop(words);
                        shrink_back(res, before);
                        return Err(pyerr(err));
                    }
                };
                for (at, value) in self.values(cells).enumerate() {
                    if out.len() >= n {
                        let actual = out.len() + 1;
                        drop(out);
                        drop(words);
                        shrink_back(res, before);
                        return Err(row_count_changed(n, actual));
                    }
                    let v = match value {
                        Ok(Some(class)) if self.masked && self.is_missing(class) => 0.0,
                        Ok(Some(Class::Float(x))) => {
                            mark_valid(&mut words, at);
                            x
                        }
                        Ok(Some(Class::Int(x))) => match i64_to_f64_exact(x) {
                            Some(x) => {
                                mark_valid(&mut words, at);
                                x
                            }
                            None => {
                                drop(out);
                                drop(words);
                                shrink_back(res, before);
                                return Ok(None);
                            }
                        },
                        Ok(Some(Class::Bool(b))) => {
                            mark_valid(&mut words, at);
                            f64::from(u8::from(b))
                        }
                        Ok(_) => {
                            drop(out);
                            drop(words);
                            shrink_back(res, before);
                            return Ok(None);
                        }
                        Err(err) => {
                            drop(out);
                            drop(words);
                            shrink_back(res, before);
                            return Err(err);
                        }
                    };
                    out.push(v);
                }
                if out.len() != n {
                    let actual = out.len();
                    drop(out);
                    drop(words);
                    shrink_back(res, before);
                    return Err(row_count_changed(n, actual));
                }
                let validity = finish_validity_words(words, n, res)?;
                let buf = finish_vec_carved(out, res, "float64 values")?;
                Column::from_f64_buffer(buf, validity).map(Some).map_err(pyerr)
            }
            DType::Utf8 => unreachable!("handled above"),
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
    /// changed), checked against the priced bytes, then built directly on `res`.
    fn build_text(
        &self,
        cells: &[Bound<'py, PyAny>],
        planned: Planned,
        res: &mut MemoryReservation,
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
        check_str_column_bounds(self.rows, data, nulls, planned)?;
        let before = res.logical_bytes();
        let mut words = alloc_validity_words(self.rows, nulls, res)?;
        let strbuf = {
            let mut builder = match FundedStrBuilder::try_with_capacity(
                self.rows,
                data as usize,
                res,
            ) {
                Ok(b) => b,
                Err(err) => {
                    drop(words);
                    shrink_back(res, before);
                    return Err(pyerr(err));
                }
            };
            let mut held = self.held.iter().peekable();
            for (at, item) in cells.iter().enumerate() {
                match self.text_of(item, at, &mut held) {
                    Some(Some(s)) => {
                        if let Some(w) = words.as_mut() {
                            w[at / 64] |= 1u64 << (at % 64);
                        }
                        let text = match s.to_str() {
                            Ok(t) => t,
                            Err(err) => {
                                drop(builder);
                                drop(words);
                                shrink_back(res, before);
                                return Err(err);
                            }
                        };
                        if let Err(err) = builder.try_push(text) {
                            drop(builder);
                            drop(words);
                            shrink_back(res, before);
                            return Err(pyerr(err));
                        }
                    }
                    Some(None) => {
                        if let Err(err) = builder.try_push("") {
                            drop(builder);
                            drop(words);
                            shrink_back(res, before);
                            return Err(pyerr(err));
                        }
                    }
                    None => {
                        drop(builder);
                        drop(words);
                        shrink_back(res, before);
                        return Ok(None);
                    }
                }
            }
            match builder.finish() {
                Ok(sb) => sb,
                Err(err) => {
                    drop(words);
                    shrink_back(res, before);
                    return Err(pyerr(err));
                }
            }
        };
        let validity = finish_validity_words(words, self.rows, res)?;
        Column::from_str_buffer(strbuf, validity)
            .map(Some)
            .map_err(pyerr)
    }
}

pub(super) fn check_str_column_bounds(
    len: usize,
    data_bytes: u128,
    has_nulls: bool,
    planned: Planned,
) -> PyResult<u128> {
    let limit = isize::MAX as u128;
    let offsets_ok = (len as u128)
        .checked_add(1)
        .and_then(|n| n.checked_mul(std::mem::size_of::<i64>() as u128))
        .is_some_and(|bytes| bytes <= limit);
    let validity_ok = !has_nulls || crate::frame_input::mask_bytes(len) <= limit;
    if !offsets_ok || data_bytes > limit || !validity_ok {
        return Err(pyerr(capacity_overflow("string bytes")));
    }
    let total = str_column_bytes(len, data_bytes, has_nulls);
    if let Some(planned) = planned {
        planned.check_text_price(len, total)?;
    }
    Ok(total)
}

mod declared;
pub(crate) use declared::*;
