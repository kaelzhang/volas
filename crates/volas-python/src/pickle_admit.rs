//! Read the plain Python pickle transport into checked physical Rust data
//! using continuous single-reservation admission (AR7 §6.3): admit cumulative
//! index, columns, validity masks, and frame fields onto one live
//! `MemoryReservation`, validate invariants, then carve retained holds into
//! materialized storage without releasing and reacquiring capacity between phases.

use std::alloc::{alloc, Layout};

use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use volas_core::budget::{
    capacity_overflow, MemoryBudget, MemoryReservation, ReservationHashSet,
};
use volas_core::index::SharedIndex;
use volas_core::{Buffer, Column, DType, DataFrame, Element, StrBuffer, Validity, VolasError};
use volas_directive::live::LiveFrame;

use crate::errors::{pyerr, service_pyerr};
use crate::numpy_input::{NumpyInput, Plain};
use crate::pickle::{
    entry, field_list, malformed, require_list_owned, require_str, require_str_owned, require_tuple,
};
use crate::sequence::{code_point_copy, Utf8Counter};

mod index;
pub(crate) use index::IndexPlan;
#[cfg(test)]
pub(crate) use index::read_index;

pub(super) fn require_unchanged(actual: usize, expected: usize) -> PyResult<()> {
    if actual != expected {
        return Err(malformed("state mutated while unpickling"));
    }
    Ok(())
}

pub(crate) fn field_count(state: &Bound<'_, PyDict>, expected: usize) -> PyResult<()> {
    if state.len() != expected {
        return Err(malformed("invalid record fields"));
    }
    for item in crate::sequence::dict_items(state) {
        let (key, _) = item?;
        if !key.is_exact_instance_of::<PyString>() {
            return Err(malformed("invalid record fields"));
        }
    }
    Ok(())
}

/// Allocate an exact-capacity `Vec<T>` whose `cap * size_of::<T>()` bytes are
/// already admitted on a live [`MemoryReservation`] (AR7 §2.3, §6.3).
fn alloc_pre_funded_vec<T>(cap: usize, role: &'static str) -> PyResult<Vec<T>> {
    if cap == 0 || size_of::<T>() == 0 {
        return Ok(Vec::new());
    }
    let layout = Layout::array::<T>(cap).map_err(|_| pyerr(capacity_overflow(role)))?;
    // SAFETY: `layout.size() > 0` because `cap > 0` and `size_of::<T>() > 0`.
    let raw = unsafe { alloc(layout) }.cast::<T>();
    if raw.is_null() {
        return Err(pyerr(VolasError::allocator_failure(cap, role)));
    }
    // SAFETY: `raw` was allocated by the global allocator with `Layout::array::<T>(cap)`.
    Ok(unsafe { Vec::from_raw_parts(raw, 0, cap) })
}

pub(crate) fn read_name(
    value: Bound<'_, PyAny>,
    role: &'static str,
    res: &mut MemoryReservation,
) -> PyResult<Option<String>> {
    if value.is_none() {
        return Ok(None);
    }
    read_text(require_str(&value, role)?, role, res).map(Some)
}

fn read_text(
    text: &Bound<'_, PyString>,
    role: &'static str,
    res: &mut MemoryReservation,
) -> PyResult<String> {
    let len = Utf8Counter::default().count(text)?;
    res.try_grow(len as u128, role).map_err(pyerr)?;
    code_point_copy(text, role)
}

pub(super) fn admit_numpy_bytes(
    len: usize,
    elem_bytes: usize,
    res: &mut MemoryReservation,
) -> PyResult<()> {
    let bytes = (len as u128)
        .checked_mul(elem_bytes as u128)
        .ok_or_else(|| pyerr(capacity_overflow("NumPy values")))?;
    res.try_grow(bytes, "NumPy values").map_err(pyerr)
}

fn array_len<T: Plain>(values: &Bound<'_, PyAny>) -> PyResult<usize> {
    NumpyInput::<T>::inspect(values)?
        .map(|view| view.len())
        .ok_or_else(|| {
            malformed("column values must be a one-dimensional array of the declared dtype")
        })
}

pub(super) fn read_funded_buffer<T: Plain + Element>(
    values: &Bound<'_, PyAny>,
    expected_len: usize,
    role: &'static str,
    res: &mut MemoryReservation,
) -> PyResult<Buffer<T>> {
    let view = NumpyInput::<T>::inspect(values)?.ok_or_else(|| {
        malformed(&format!(
            "{role} must be a one-dimensional array of the declared dtype"
        ))
    })?;
    require_unchanged(view.len(), expected_len)?;
    let bytes = (expected_len as u128)
        .checked_mul(size_of::<T>() as u128)
        .ok_or_else(|| pyerr(capacity_overflow(role)))?;
    // Carve before allocating so `out` drops strictly before `carved` on error/unwind.
    let carved = res
        .carve_retained(bytes.min(u64::MAX as u128) as u64, role)
        .map_err(pyerr)?;
    let mut out = alloc_pre_funded_vec::<T>(expected_len, role)?;
    match view.as_slice() {
        Some(slice) => out.extend_from_slice(slice),
        None => out.extend(view.iter()),
    }
    Buffer::try_from_vec_with_reservation(out, carved).map_err(pyerr)
}

pub(super) struct StrScan<'py> {
    pub(super) list: Bound<'py, PyList>,
    pub(super) len: usize,
    pub(super) data_bytes: usize,
    pub(super) largest: usize,
}

impl<'py> StrScan<'py> {
    pub(super) fn admit(
        list: Bound<'py, PyList>,
        role: &'static str,
        res: &mut MemoryReservation,
    ) -> PyResult<Self> {
        let len = list.len();
        let off_len = (len as u128)
            .checked_add(1)
            .ok_or_else(|| pyerr(capacity_overflow(role)))?;
        let offsets = off_len
            .checked_mul(size_of::<i64>() as u128)
            .ok_or_else(|| pyerr(capacity_overflow(role)))?;
        res.try_grow(offsets, role).map_err(pyerr)?;
        let mut counter = Utf8Counter::default();
        let mut data_bytes = 0usize;
        let mut largest = 0usize;
        for value in list.iter() {
            let cell_bytes = counter.count(require_str(&value, role)?)?;
            data_bytes = data_bytes
                .checked_add(cell_bytes)
                .ok_or_else(|| pyerr(capacity_overflow("pickle string payload")))?;
            largest = largest.max(cell_bytes);
            res.try_grow(cell_bytes as u128, role).map_err(pyerr)?;
        }
        Ok(Self {
            list,
            len,
            data_bytes,
            largest,
        })
    }
}

pub(super) fn read_strings_checked(
    scan: StrScan<'_>,
    validity: &Validity,
    res: &mut MemoryReservation,
) -> PyResult<StrBuffer> {
    require_unchanged(scan.list.len(), scan.len)?;
    let off_len = scan
        .len
        .checked_add(1)
        .ok_or_else(|| pyerr(capacity_overflow("string offsets")))?;
    let off_bytes = (off_len as u128)
        .checked_mul(size_of::<i64>() as u128)
        .ok_or_else(|| pyerr(capacity_overflow("string offsets")))?;
    let scratch = scan.largest as u128;
    res.try_grow(scratch, "pickle string encoding")
        .map_err(pyerr)?;
    // Carve holds before allocating so `data` / `offsets` drop strictly before
    // `data_res` / `off_res` on any error or unwind (AR7 §5.2).
    let off_res = res
        .carve_retained(off_bytes.min(u64::MAX as u128) as u64, "string offsets")
        .map_err(pyerr)?;
    let data_res = res
        .carve_retained(
            (scan.data_bytes as u128).min(u64::MAX as u128) as u64,
            "string bytes",
        )
        .map_err(pyerr)?;
    let mut offsets = alloc_pre_funded_vec::<i64>(off_len, "string offsets")?;
    let mut data = alloc_pre_funded_vec::<u8>(scan.data_bytes, "string bytes")?;
    offsets.push(0);
    let mut count = 0usize;
    let mut written = 0usize;
    for value in scan.list.iter() {
        let text_obj = value
            .cast_exact::<PyString>()
            .map_err(|_| malformed("state mutated while unpickling"))?;
        let text = code_point_copy(text_obj, "pickle strings")?;
        if count == scan.len || text.len() > scan.data_bytes - written {
            return Err(malformed("state mutated while unpickling"));
        }
        data.extend_from_slice(text.as_bytes());
        written += text.len();
        offsets.push(written as i64);
        count += 1;
    }
    res.shrink(scratch.min(u64::MAX as u128) as u64);
    require_unchanged(count, scan.len)?;
    let str_buf =
        StrBuffer::try_from_vecs_with_reservations(offsets, off_res, data, data_res)
            .map_err(pyerr)?;
    if !validity.covers(str_buf.len()) {
        return Err(pyerr(VolasError::Value(format!(
            "invalid string buffer: validity does not cover {} cells",
            str_buf.len()
        ))));
    }
    Ok(str_buf)
}

fn bool_view<'py>(array: &Bound<'py, PyAny>, subject: &str) -> PyResult<NumpyInput<'py, u8>> {
    let array = array
        .cast::<PyArray1<bool>>()
        .map_err(|_| malformed(&format!("{subject} not a 1-D bool array")))?;
    NumpyInput::<u8>::from_untyped(array.as_untyped(), "pickle bool array")
}

fn set_bit_range(words: &mut [u64], start: usize, end: usize) {
    if start >= end {
        return;
    }
    let (first, last) = (start / 64, (end - 1) / 64);
    let start_mask = u64::MAX << (start % 64);
    let end_mask = if end.is_multiple_of(64) {
        u64::MAX
    } else {
        (1u64 << (end % 64)) - 1
    };
    if first == last {
        words[first] |= start_mask & end_mask;
    } else {
        words[first] |= start_mask;
        words[first + 1..last].fill(u64::MAX);
        words[last] |= end_mask;
    }
}

enum ValidityBuild {
    Dense,
    Prefix { missing: usize, seen_valid: bool },
    // Field order is load-bearing (AR7 §5.2): `words` drops strictly BEFORE `res`.
    Packed { words: Vec<u64>, res: MemoryReservation },
}

fn build_funded_validity(
    bits: &NumpyInput<'_, u8>,
    na_admitted: u128,
    res: &mut MemoryReservation,
) -> PyResult<Validity> {
    let len = bits.len();
    let word_count = len.div_ceil(64);
    let word_bytes = (word_count as u128).saturating_mul(size_of::<u64>() as u128);
    let mut state = ValidityBuild::Dense;
    let alloc_packed = |valid_start: usize, valid_end: usize, res: &mut MemoryReservation| {
        let carved = res
            .carve_retained(word_bytes.min(u64::MAX as u128) as u64, "pickle validity")
            .map_err(pyerr)?;
        let mut words = alloc_pre_funded_vec::<u64>(word_count, "pickle validity")?;
        words.resize(word_count, 0);
        set_bit_range(&mut words, valid_start, valid_end);
        Ok::<_, PyErr>(ValidityBuild::Packed { words, res: carved })
    };
    for (i, missing) in bits.iter().enumerate() {
        let valid = missing == 0;
        match &mut state {
            ValidityBuild::Dense if !valid => {
                if i == 0 {
                    state = ValidityBuild::Prefix {
                        missing: 1,
                        seen_valid: false,
                    };
                } else {
                    state = alloc_packed(0, i, res)?;
                }
            }
            ValidityBuild::Dense => {}
            ValidityBuild::Prefix {
                missing,
                seen_valid,
            } => {
                if valid {
                    *seen_valid = true;
                } else if !*seen_valid {
                    *missing += 1;
                } else {
                    let start = *missing;
                    state = alloc_packed(start, i, res)?;
                }
            }
            ValidityBuild::Packed { words, .. } => {
                if valid {
                    words[i / 64] |= 1u64 << (i % 64);
                }
            }
        }
    }
    match state {
        ValidityBuild::Dense => {
            res.shrink(na_admitted.min(u64::MAX as u128) as u64);
            Err(malformed("a dense column must omit its NA bitmap"))
        }
        ValidityBuild::Prefix { missing, .. } => {
            res.shrink(na_admitted.min(u64::MAX as u128) as u64);
            Ok(Validity::missing_prefix(len, missing))
        }
        ValidityBuild::Packed {
            words,
            res: words_res,
        } => {
            let excess = na_admitted.saturating_sub(word_bytes);
            res.shrink(excess.min(u64::MAX as u128) as u64);
            let validity = Validity::from_words_funded(words, len, words_res).map_err(pyerr)?;
            if !validity.has_nulls() {
                return Err(malformed("a dense column must omit its NA bitmap"));
            }
            Ok(validity)
        }
    }
}

pub(crate) struct ColumnPlan<'py> {
    dtype: DType,
    values: Bound<'py, PyAny>,
    rows: usize,
    str_scan: Option<StrScan<'py>>,
    na: Option<(Bound<'py, PyAny>, usize, u128)>,
}

impl<'py> ColumnPlan<'py> {
    /// Phase 1a: validate column record structure/types and admit all value, string,
    /// and NA-mask bytes onto the single live `res` without allocating payload buffers.
    pub(crate) fn admit_budget(
        state: &Bound<'py, PyAny>,
        res: &mut MemoryReservation,
    ) -> PyResult<Self> {
        let state = require_tuple(state, "column record")?;
        if state.len() != 3 {
            return Err(malformed("invalid column record fields"));
        }
        let dtype = require_str_owned(state.get_item(0)?, "column dtype")?;
        let dtype =
            DType::from_name(dtype.to_str()?).ok_or_else(|| malformed("unknown column dtype"))?;
        let values = state.get_item(1)?;
        let (rows, str_scan) = match dtype {
            DType::F64 => {
                let len = array_len::<f64>(&values)?;
                admit_numpy_bytes(len, size_of::<f64>(), res)?;
                (len, None)
            }
            DType::F32 => {
                let len = array_len::<f32>(&values)?;
                admit_numpy_bytes(len, size_of::<f32>(), res)?;
                (len, None)
            }
            DType::I64 | DType::Datetime => {
                let len = array_len::<i64>(&values)?;
                admit_numpy_bytes(len, size_of::<i64>(), res)?;
                (len, None)
            }
            DType::I32 => {
                let len = array_len::<i32>(&values)?;
                admit_numpy_bytes(len, size_of::<i32>(), res)?;
                (len, None)
            }
            DType::Bool => {
                let len = bool_view(&values, "bool values are")?.len();
                admit_numpy_bytes(len, size_of::<bool>(), res)?;
                (len, None)
            }
            DType::Utf8 => {
                let list = require_list_owned(
                    values.clone(),
                    "str column values",
                    "pickle strings",
                    size_of::<usize>(),
                    |item| item.is_exact_instance_of::<PyString>(),
                )?;
                let scan = StrScan::admit(list, "pickle strings", res)?;
                let len = scan.len;
                (len, Some(scan))
            }
        };
        let na_obj = state.get_item(2)?;
        let na = if na_obj.is_none() {
            None
        } else {
            let len = bool_view(&na_obj, "NA bitmap is")?.len();
            let packed_bytes = (len.div_ceil(64) as u128).saturating_mul(size_of::<u64>() as u128);
            let na_admitted = (len as u128).max(packed_bytes);
            res.try_grow(na_admitted, "NumPy values").map_err(pyerr)?;
            Some((na_obj, len, na_admitted))
        };
        Ok(Self {
            dtype,
            values,
            rows,
            str_scan,
            na,
        })
    }

    /// Phase 1b: validate height and NA-bitmap invariants without allocating.
    pub(crate) fn validate(&self, expected_rows: usize, name: Option<&str>) -> PyResult<()> {
        if self.rows != expected_rows {
            let message = match name {
                Some(name) => {
                    format!(
                        "column \"{name}\" has length {} but frame height is {expected_rows}",
                        self.rows
                    )
                }
                None => format!("index length {expected_rows} != series length {}", self.rows),
            };
            return Err(pyerr(VolasError::Shape(message)));
        }
        if let Some((na_obj, na_len, _)) = &self.na {
            let bits = bool_view(na_obj, "NA bitmap is")?;
            require_unchanged(bits.len(), *na_len)?;
            if bits.len() != self.rows {
                return Err(malformed(&format!(
                    "an NA bitmap of {} cells for {} values",
                    bits.len(),
                    self.rows
                )));
            }
            if !bits.iter().any(|missing| missing != 0) {
                return Err(malformed("a dense column must omit its NA bitmap"));
            }
        }
        Ok(())
    }

    /// Phase 2: materialize the admitted, validated column by carving retained holds
    /// directly from the live `res` (no release-and-reacquire gap).
    pub(crate) fn materialize(self, res: &mut MemoryReservation) -> PyResult<Column> {
        let valid = match self.na {
            None => Validity::dense(),
            Some((na_obj, na_len, na_admitted)) => {
                let bits = bool_view(&na_obj, "NA bitmap is")?;
                require_unchanged(bits.len(), na_len)?;
                if bits.len() != self.rows {
                    return Err(malformed(&format!(
                        "an NA bitmap of {} cells for {} values",
                        bits.len(),
                        self.rows
                    )));
                }
                build_funded_validity(&bits, na_admitted, res)?
            }
        };
        const VALUES: &str = "pickle column values";
        match self.dtype {
            DType::F64 => Column::from_f64_buffer(
                read_funded_buffer(&self.values, self.rows, VALUES, res)?,
                valid,
            ),
            DType::F32 => Column::from_f32_buffer(
                read_funded_buffer(&self.values, self.rows, VALUES, res)?,
                valid,
            ),
            DType::I64 => Column::from_i64_buffer(
                read_funded_buffer(&self.values, self.rows, VALUES, res)?,
                valid,
            ),
            DType::I32 => Column::from_i32_buffer(
                read_funded_buffer(&self.values, self.rows, VALUES, res)?,
                valid,
            ),
            DType::Datetime => Column::from_datetime_buffer(
                read_funded_buffer(&self.values, self.rows, VALUES, res)?,
                valid,
            ),
            DType::Bool => {
                let view = bool_view(&self.values, "bool values are")?;
                require_unchanged(view.len(), self.rows)?;
                let carved = res
                    .carve_retained((self.rows as u128).min(u64::MAX as u128) as u64, VALUES)
                    .map_err(pyerr)?;
                let mut copied = alloc_pre_funded_vec::<bool>(self.rows, VALUES)?;
                for byte in view.iter() {
                    copied.push(byte != 0);
                }
                let buffer = Buffer::try_from_vec_with_reservation(copied, carved).map_err(pyerr)?;
                Column::from_bool_buffer(buffer, valid)
            }
            DType::Utf8 => {
                let scan = self.str_scan.expect("utf8 column carries StrScan");
                let str_buf = read_strings_checked(scan, &valid, res)?;
                Column::from_str_buffer(str_buf, valid)
            }
        }
        .map_err(pyerr)
    }
}

#[cfg(test)]
pub(crate) fn materialize_column(
    state: &Bound<'_, PyAny>,
    expected_rows: usize,
    name: Option<&str>,
    budget: &mut MemoryBudget,
) -> PyResult<Column> {
    let mut res = budget
        .try_reserve(0, "pickle column values")
        .map_err(pyerr)?;
    let plan = ColumnPlan::admit_budget(state, &mut res)?;
    plan.validate(expected_rows, name)?;
    plan.materialize(&mut res)
}

pub(crate) fn decode_frame(
    state: &Bound<'_, PyDict>,
    continuation: Option<&[u8]>,
    budget: &mut MemoryBudget,
) -> PyResult<DataFrame> {
    let mut res = budget
        .try_reserve(0, "pickle frame fields")
        .map_err(pyerr)?;
    decode_frame_with_res(state, continuation, &mut res, budget)
}

/// Decode a frame continuously on the caller's single live [`MemoryReservation`]
/// (which also keeps continuation transport bytes admitted when restoring a `LiveFrame`).
pub(crate) fn decode_frame_with_res(
    state: &Bound<'_, PyDict>,
    continuation: Option<&[u8]>,
    res: &mut MemoryReservation,
    budget: &MemoryBudget,
) -> PyResult<DataFrame> {
    let base_logical = res.logical_bytes();
    // Phase 1a: admit all index, column, and field budgets onto `res` before any invariant check or copy.
    let mut index_plan = IndexPlan::admit_budget(&entry(state, "index")?, res)?;
    let records = field_list(
        state,
        "columns",
        "column labels",
        size_of::<usize>(),
        |item| item.is_exact_instance_of::<PyTuple>(),
    )?;
    let names = if continuation.is_some() {
        None
    } else {
        Some(field_list(
            state,
            "names",
            "column labels",
            size_of::<usize>(),
            |item| item.is_exact_instance_of::<PyString>(),
        )?)
    };
    let width = records.len();
    if names.as_ref().is_some_and(|names| names.len() != width) {
        return Err(malformed("column names and values have different lengths"));
    }
    let fields_bytes = (width as u128)
        .checked_mul(size_of::<(String, Column)>() as u128)
        .ok_or_else(|| pyerr(capacity_overflow("pickle frame fields")))?;
    res.try_grow(fields_bytes, "pickle frame fields")
        .map_err(pyerr)?;
    let mut name_objs = Vec::with_capacity(width.min(1024));
    let mut col_plans = Vec::with_capacity(width.min(1024));
    for (pos, record) in records.iter().enumerate() {
        let (name_obj, values) = if let Some(names) = &names {
            (names.get_item(pos)?, record)
        } else {
            let pair = require_tuple(&record, "named column")?;
            if pair.len() != 2 {
                return Err(malformed("invalid named column fields"));
            }
            (pair.get_item(0)?, pair.get_item(1)?)
        };
        let name_py = require_str_owned(name_obj, "column name")?;
        let name_bytes = Utf8Counter::default().count(&name_py)? as u128;
        res.try_grow(name_bytes, "pickle column name")
            .map_err(pyerr)?;
        let plan = ColumnPlan::admit_budget(&values, res)?;
        name_objs.push(name_py);
        col_plans.push(plan);
    }

    // Phase 1b: validate all invariants (index, Row height, duplicate names, column
    // shapes/NA bitmaps, and continuation envelope/binding) with zero payload copies.
    index_plan.validate(res, budget)?;
    if continuation.is_none() && index_plan.len() != 1 {
        return Err(malformed("a Row of other than one row"));
    }
    let mut out_names = alloc_pre_funded_vec::<String>(width, "pickle frame names")?;
    if width <= 16 {
        for name_py in &name_objs {
            let name = code_point_copy(name_py, "pickle column name")?;
            if out_names.iter().any(|existing| existing == &name) {
                return Err(pyerr(VolasError::Value(format!(
                    "duplicate column name \"{name}\""
                ))));
            }
            out_names.push(name);
        }
    } else {
        let mut seen = ReservationHashSet::<String>::try_with_capacity(
            width.min(1024),
            budget,
            "pickle frame names",
        )
        .map_err(pyerr)?;
        for name_py in &name_objs {
            let name = code_point_copy(name_py, "pickle column name")?;
            if !seen.try_insert(name.clone()).map_err(pyerr)? {
                return Err(pyerr(VolasError::Value(format!(
                    "duplicate column name \"{name}\""
                ))));
            }
            out_names.push(name);
        }
        drop(seen);
    }
    let height = index_plan.len();
    for (name, plan) in out_names.iter().zip(&col_plans) {
        plan.validate(height, Some(name))?;
    }
    if let Some(record) = continuation {
        let col_meta: Vec<(&str, DType)> = out_names
            .iter()
            .zip(&col_plans)
            .map(|(name, plan)| (name.as_str(), plan.dtype))
            .collect();
        let tz_name = index_plan.tz_name();
        LiveFrame::preflight_continuation(
            record,
            height,
            &col_meta,
            index_plan.index_kind(),
            index_plan.name_str(),
            tz_name.as_deref(),
        )
        .map_err(service_pyerr)?;
    }

    // Phase 2: materialize admitted, validated index and columns by carving from `res`.
    let index = index_plan.materialize(res, budget)?;
    let cols_dir_bytes = (width as u128)
        .checked_mul(size_of::<Column>() as u128)
        .ok_or_else(|| pyerr(capacity_overflow("pickle frame columns")))?;
    let cols_res = res
        .carve_retained(
            cols_dir_bytes.min(u64::MAX as u128) as u64,
            "pickle frame columns",
        )
        .map_err(pyerr)?;
    let mut out_columns = alloc_pre_funded_vec::<Column>(width, "pickle frame columns")?;
    for plan in col_plans {
        out_columns.push(plan.materialize(res)?);
    }
    let cols_hold = cols_res.into_hold().map_err(pyerr)?;
    let shared_index = SharedIndex::try_new_funded(index).map_err(pyerr)?;
    let frame = DataFrame::try_from_funded_parts(
        out_names,
        out_columns,
        cols_hold,
        shared_index,
        Some(height),
        res,
        budget,
    )
    .map_err(pyerr)?;
    // Release any leftover frame-field padding while keeping the caller's base
    // reservation (e.g., continuation transport bytes) continuously live.
    let excess = res.logical_bytes().saturating_sub(base_logical);
    res.shrink(excess);
    Ok(frame)
}

#[cfg(test)]
mod credit_tests;
