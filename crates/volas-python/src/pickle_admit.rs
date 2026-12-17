//! Read the plain Python pickle transport into checked physical Rust data
//! using two-phase admission (budget + invariant validation before materialization).

use std::cmp::Ordering;
use std::collections::HashSet;

use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use volas_core::{
    Column, DType, DataFrame, MemoryBudget, StrBuffer, StrBufferBuilder, Validity, VolasError,
};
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LabelScan {
    Monotonic,
    AdjacentDuplicate,
    Unordered,
}

pub(super) fn scan_order<T: Ord>(mut labels: impl Iterator<Item = T>) -> LabelScan {
    let Some(mut prev) = labels.next() else {
        return LabelScan::Monotonic;
    };
    let (mut inc, mut dec) = (true, true);
    for cur in labels {
        match prev.cmp(&cur) {
            Ordering::Equal => return LabelScan::AdjacentDuplicate,
            Ordering::Less => dec = false,
            Ordering::Greater => inc = false,
        }
        if !inc && !dec {
            return LabelScan::Unordered;
        }
        prev = cur;
    }
    LabelScan::Monotonic
}

pub(super) fn code_point_order(a: &Bound<'_, PyString>, b: &Bound<'_, PyString>) -> Ordering {
    // SAFETY: two live `str` objects borrowed for the call; the comparison runs no Python code.
    let order = unsafe { pyo3::ffi::PyUnicode_Compare(a.as_ptr(), b.as_ptr()) };
    order.cmp(&0)
}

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

pub(crate) fn read_name(
    value: Bound<'_, PyAny>,
    role: &'static str,
    budget: &mut MemoryBudget,
) -> PyResult<Option<String>> {
    if value.is_none() {
        return Ok(None);
    }
    read_text(require_str(&value, role)?, role, budget).map(Some)
}

fn read_text(
    text: &Bound<'_, PyString>,
    role: &'static str,
    budget: &mut MemoryBudget,
) -> PyResult<String> {
    let len = Utf8Counter::default().count(text)?;
    charge(budget, 1, len as u128, role)?;
    code_point_copy(text, role)
}

fn charge(
    budget: &mut MemoryBudget,
    count: usize,
    bytes: u128,
    role: &'static str,
) -> PyResult<()> {
    let mut scope = budget.scope();
    scope.charge_persistent(count, bytes, role).map_err(pyerr)?;
    scope.commit();
    Ok(())
}

pub(super) fn admit_bytes_total(
    count: usize,
    bytes: u128,
    role: &'static str,
    total: &mut u128,
    budget: &MemoryBudget,
) -> PyResult<()> {
    let next = total
        .checked_add(bytes)
        .ok_or_else(|| pyerr(volas_core::materialization::capacity_overflow(role)))?;
    budget.check_transient(count, next, role).map_err(pyerr)?;
    *total = next;
    Ok(())
}

pub(super) fn admit_numpy_bytes(
    len: usize,
    elem_bytes: usize,
    total: &mut u128,
    budget: &MemoryBudget,
) -> PyResult<()> {
    let bytes = (len as u128)
        .checked_mul(elem_bytes as u128)
        .ok_or_else(|| pyerr(volas_core::materialization::capacity_overflow("NumPy values")))?;
    admit_bytes_total(len, bytes, "NumPy values", total, budget)
}

fn array_len<T: Plain>(values: &Bound<'_, PyAny>) -> PyResult<usize> {
    NumpyInput::<T>::inspect(values)?
        .map(|view| view.len())
        .ok_or_else(|| {
            malformed("column values must be a one-dimensional array of the declared dtype")
        })
}

pub(super) fn read_array_checked<T: Plain>(
    values: &Bound<'_, PyAny>,
    expected_len: usize,
    role: &'static str,
    budget: &mut MemoryBudget,
) -> PyResult<Vec<T>> {
    let view = NumpyInput::<T>::inspect(values)?.ok_or_else(|| {
        malformed(&format!(
            "{role} must be a one-dimensional array of the declared dtype"
        ))
    })?;
    require_unchanged(view.len(), expected_len)?;
    charge(
        budget,
        view.len(),
        view.len() as u128 * size_of::<T>() as u128,
        role,
    )?;
    view.into_vec()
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
        total: &mut u128,
        budget: &MemoryBudget,
    ) -> PyResult<Self> {
        let len = list.len();
        let offsets = (len as u128 + 1) * size_of::<i64>() as u128;
        admit_bytes_total(len, offsets, role, total, budget)?;
        let mut counter = Utf8Counter::default();
        let mut data_bytes = 0usize;
        let mut largest = 0usize;
        for value in list.iter() {
            let cell_bytes = counter.count(require_str(&value, role)?)?;
            data_bytes = data_bytes.checked_add(cell_bytes).ok_or_else(|| {
                pyerr(volas_core::materialization::capacity_overflow(
                    "pickle string payload",
                ))
            })?;
            largest = largest.max(cell_bytes);
            admit_bytes_total(len, cell_bytes as u128, role, total, budget)?;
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
    budget: &mut MemoryBudget,
) -> PyResult<StrBuffer> {
    require_unchanged(scan.list.len(), scan.len)?;
    charge(
        budget,
        scan.len,
        scan.data_bytes as u128 + (scan.len as u128 + 1) * size_of::<i64>() as u128,
        "pickle strings",
    )?;
    let _text = budget
        .workspace("pickle string encoding")
        .reserve(1, scan.largest as u128)
        .map_err(pyerr)?;
    let mut builder =
        StrBufferBuilder::try_with_capacities(scan.len, scan.data_bytes).map_err(pyerr)?;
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
        builder.push(&text);
        count += 1;
        written += text.len();
    }
    require_unchanged(count, scan.len)?;
    Ok(builder.finish())
}

fn bool_view<'py>(array: &Bound<'py, PyAny>, subject: &str) -> PyResult<NumpyInput<'py, u8>> {
    let array = array
        .cast::<PyArray1<bool>>()
        .map_err(|_| malformed(&format!("{subject} not a 1-D bool array")))?;
    NumpyInput::<u8>::from_untyped(array.as_untyped(), "pickle bool array")
}

pub(crate) struct ColumnPlan<'py> {
    dtype: DType,
    values: Bound<'py, PyAny>,
    rows: usize,
    str_scan: Option<StrScan<'py>>,
    na: Option<(Bound<'py, PyAny>, usize)>,
}

impl<'py> ColumnPlan<'py> {
    /// Phase 1a: validate column record structure/types and admit all value, string,
    /// and NA-mask bytes to `total` / `budget` without allocating payload buffers.
    pub(crate) fn admit_budget(
        state: &Bound<'py, PyAny>,
        total: &mut u128,
        budget: &MemoryBudget,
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
                admit_numpy_bytes(len, size_of::<f64>(), total, budget)?;
                (len, None)
            }
            DType::F32 => {
                let len = array_len::<f32>(&values)?;
                admit_numpy_bytes(len, size_of::<f32>(), total, budget)?;
                (len, None)
            }
            DType::I64 | DType::Datetime => {
                let len = array_len::<i64>(&values)?;
                admit_numpy_bytes(len, size_of::<i64>(), total, budget)?;
                (len, None)
            }
            DType::I32 => {
                let len = array_len::<i32>(&values)?;
                admit_numpy_bytes(len, size_of::<i32>(), total, budget)?;
                (len, None)
            }
            DType::Bool => {
                let len = bool_view(&values, "bool values are")?.len();
                admit_numpy_bytes(len, size_of::<bool>(), total, budget)?;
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
                let scan = StrScan::admit(list, "pickle strings", total, budget)?;
                let len = scan.len;
                (len, Some(scan))
            }
        };
        let na_obj = state.get_item(2)?;
        let na = if na_obj.is_none() {
            None
        } else {
            let len = bool_view(&na_obj, "NA bitmap is")?.len();
            admit_numpy_bytes(len, size_of::<bool>(), total, budget)?;
            Some((na_obj, len))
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
                    format!("column \"{name}\" has length {} but frame height is {expected_rows}", self.rows)
                }
                None => format!("index length {expected_rows} != series length {}", self.rows),
            };
            return Err(pyerr(VolasError::Shape(message)));
        }
        if let Some((na_obj, na_len)) = &self.na {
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

    /// Phase 2: materialize the admitted, validated column into physical Rust storage.
    pub(crate) fn materialize(self, budget: &mut MemoryBudget) -> PyResult<Column> {
        let valid = match self.na {
            None => Validity::dense(),
            Some((na_obj, na_len)) => {
                let bits = bool_view(&na_obj, "NA bitmap is")?;
                require_unchanged(bits.len(), na_len)?;
                if bits.len() != self.rows {
                    return Err(malformed(&format!(
                        "an NA bitmap of {} cells for {} values",
                        bits.len(),
                        self.rows
                    )));
                }
                charge(
                    budget,
                    bits.len(),
                    (bits.len() as u128).div_ceil(64) * 8,
                    "pickle validity",
                )?;
                let validity =
                    Validity::from_valid_iter(bits.len(), bits.iter().map(|missing| missing == 0))
                        .map_err(pyerr)?;
                if !validity.has_nulls() {
                    return Err(malformed("a dense column must omit its NA bitmap"));
                }
                validity
            }
        };
        const VALUES: &str = "pickle column values";
        match self.dtype {
            DType::F64 => {
                Column::f64_with(read_array_checked(&self.values, self.rows, VALUES, budget)?, valid)
            }
            DType::F32 => {
                Column::f32_with(read_array_checked(&self.values, self.rows, VALUES, budget)?, valid)
            }
            DType::I64 => {
                Column::i64_with(read_array_checked(&self.values, self.rows, VALUES, budget)?, valid)
            }
            DType::I32 => {
                Column::i32_with(read_array_checked(&self.values, self.rows, VALUES, budget)?, valid)
            }
            DType::Datetime => Column::datetime_with(
                read_array_checked(&self.values, self.rows, VALUES, budget)?,
                valid,
            ),
            DType::Bool => {
                let view = bool_view(&self.values, "bool values are")?;
                require_unchanged(view.len(), self.rows)?;
                charge(budget, view.len(), view.len() as u128, VALUES)?;
                let mut copied = volas_core::reserve_rows(view.len(), VALUES).map_err(pyerr)?;
                copied.extend(view.iter().map(|byte| byte != 0));
                Column::bool_with(copied, valid)
            }
            DType::Utf8 => {
                let scan = self.str_scan.expect("utf8 column carries StrScan");
                Column::from_str_buffer(read_strings_checked(scan, budget)?, valid)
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
    let mut total = 0u128;
    let plan = ColumnPlan::admit_budget(state, &mut total, budget)?;
    plan.validate(expected_rows, name)?;
    plan.materialize(budget)
}

pub(crate) fn decode_frame(
    state: &Bound<'_, PyDict>,
    continuation: Option<&[u8]>,
    budget: &mut MemoryBudget,
) -> PyResult<DataFrame> {
    let (names, columns, index) = budget.transient(|scope| -> PyResult<_> {
        let mut total = 0u128;
        // Phase 1a: admit all index, column, and field budgets before any invariant check or copy.
        let mut index_plan = IndexPlan::admit_budget(&entry(state, "index")?, &mut total, scope)?;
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
        admit_bytes_total(
            width,
            width as u128 * size_of::<(String, Column)>() as u128,
            "pickle frame fields",
            &mut total,
            scope,
        )?;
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
            admit_bytes_total(1, name_bytes, "pickle column name", &mut total, scope)?;
            let plan = ColumnPlan::admit_budget(&values, &mut total, scope)?;
            name_objs.push(name_py);
            col_plans.push(plan);
        }

        // Phase 1b: validate all invariants (index, Row height, duplicate names, column
        // shapes/NA bitmaps, and continuation envelope/binding) with zero payload copies.
        index_plan.validate(&mut total, scope)?;
        if continuation.is_none() && index_plan.len() != 1 {
            return Err(malformed("a Row of other than one row"));
        }
        let mut out_names = volas_core::reserve_rows(width, "pickle frame names").map_err(pyerr)?;
        let mut seen = HashSet::with_capacity(width.min(1024));
        for name_py in &name_objs {
            let name = code_point_copy(name_py, "pickle column name")?;
            if !seen.insert(name.clone()) {
                return Err(pyerr(VolasError::Value(format!(
                    "duplicate column name \"{name}\""
                ))));
            }
            out_names.push(name);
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
                index_plan.kind_tag(),
                index_plan.name_str(),
                tz_name.as_deref(),
            )
            .map_err(service_pyerr)?;
        }

        // Phase 2: materialize admitted, validated index and columns.
        charge(
            scope,
            width,
            width as u128 * size_of::<(String, Column)>() as u128,
            "pickle frame fields",
        )?;
        let index = index_plan.materialize(scope)?;
        let mut out_columns =
            volas_core::reserve_rows(width, "pickle frame columns").map_err(pyerr)?;
        for plan in col_plans {
            out_columns.push(plan.materialize(scope)?);
        }
        Ok((out_names, out_columns, index))
    })?;
    DataFrame::new_in_budget(names, columns, index, budget).map_err(pyerr)
}

#[cfg(test)]
mod credit_tests;
