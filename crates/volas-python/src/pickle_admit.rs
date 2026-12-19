//! Read the plain Python pickle transport into checked physical Rust data
//! using two-phase admission (budget + invariant validation before materialization).

use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use volas_core::{
    AdmittedValidityBuilder, BudgetScope, Buffer, Column, DType, DataFrame, Element, MemoryBudget,
    StrBuffer, Validity, VolasError,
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
    total: &mut u128,
    budget: &MemoryBudget,
) -> PyResult<Option<String>> {
    if value.is_none() {
        return Ok(None);
    }
    read_text(require_str(&value, role)?, role, total, budget).map(Some)
}

fn read_text(
    text: &Bound<'_, PyString>,
    role: &'static str,
    total: &mut u128,
    budget: &MemoryBudget,
) -> PyResult<String> {
    let len = Utf8Counter::default().count(text)?;
    let _guard = reserve_bytes_total(1, len as u128, role, total, budget)?;
    code_point_copy(text, role)
}

pub(super) fn admit_bytes_total(
    count: usize,
    bytes: u128,
    role: &'static str,
    total: &mut u128,
    budget: &MemoryBudget,
) -> PyResult<()> {
    let _guard = reserve_bytes_total(count, bytes, role, total, budget)?;
    Ok(())
}

fn reserve_bytes_total(
    count: usize,
    bytes: u128,
    role: &'static str,
    total: &mut u128,
    budget: &MemoryBudget,
) -> PyResult<volas_core::MemoryReservation> {
    let next = total
        .checked_add(bytes)
        .ok_or_else(|| pyerr(volas_core::materialization::capacity_overflow(role)))?;
    let guard = crate::frame_budget::reserve_shared(budget, count, next, role)?;
    *total = next;
    Ok(guard)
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

pub(super) fn read_admitted_buffer<T: Plain + Element>(
    values: &Bound<'_, PyAny>,
    expected_len: usize,
    role: &'static str,
    scope: &mut BudgetScope<'_>,
) -> PyResult<Buffer<T>> {
    let view = NumpyInput::<T>::inspect(values)?.ok_or_else(|| {
        malformed(&format!(
            "{role} must be a one-dimensional array of the declared dtype"
        ))
    })?;
    require_unchanged(view.len(), expected_len)?;
    let mut sink = scope.sink(role);
    let mut out = sink.vec(view.len()).map_err(pyerr)?;
    match view.as_slice() {
        Some(slice) => out.try_extend_from_slice(slice, &mut sink).map_err(pyerr)?,
        None => {
            for item in view.iter() {
                out.try_push(item, &mut sink).map_err(pyerr)?;
            }
        }
    }
    let buf = Buffer::from_admitted(out, &mut sink).map_err(pyerr)?;
    Ok(buf)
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
    validity: &Validity,
    scope: &mut BudgetScope<'_>,
) -> PyResult<StrBuffer> {
    require_unchanged(scan.list.len(), scan.len)?;
    let _text = {
        let mut sink = scope.sink("pickle string encoding");
        sink.reserve(1, scan.largest as u128).map_err(pyerr)?
    };
    let mut sink = scope.sink("string offsets");
    let mut offsets = sink.vec::<i64>(scan.len + 1).map_err(pyerr)?;
    offsets.try_push(0, &mut sink).map_err(pyerr)?;
    let mut data = sink.with_role("string bytes").vec::<u8>(scan.data_bytes).map_err(pyerr)?;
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
        data.try_extend_from_slice(text.as_bytes(), &mut sink.with_role("string bytes"))
            .map_err(pyerr)?;
        written += text.len();
        offsets.try_push(written as i64, &mut sink).map_err(pyerr)?;
        count += 1;
    }
    require_unchanged(count, scan.len)?;
    let offsets = Buffer::from_admitted(offsets, &mut sink).map_err(pyerr)?;
    let data = Buffer::from_admitted(data, &mut sink.with_role("string bytes")).map_err(pyerr)?;
    StrBuffer::try_from_buffers(offsets, data, validity).map_err(pyerr)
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
    pub(crate) fn materialize(self, scope: &mut BudgetScope<'_>) -> PyResult<Column> {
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
                let mut builder =
                    AdmittedValidityBuilder::new(bits.len(), scope.sink("pickle validity"))
                        .map_err(pyerr)?;
                builder
                    .extend(bits.iter().map(|missing| missing == 0))
                    .map_err(pyerr)?;
                let validity = builder.finish().map_err(pyerr)?;
                if !validity.has_nulls() {
                    return Err(malformed("a dense column must omit its NA bitmap"));
                }
                validity
            }
        };
        const VALUES: &str = "pickle column values";
        match self.dtype {
            DType::F64 => Column::from_f64_buffer(
                read_admitted_buffer(&self.values, self.rows, VALUES, scope)?,
                valid,
            ),
            DType::F32 => Column::from_f32_buffer(
                read_admitted_buffer(&self.values, self.rows, VALUES, scope)?,
                valid,
            ),
            DType::I64 => Column::from_i64_buffer(
                read_admitted_buffer(&self.values, self.rows, VALUES, scope)?,
                valid,
            ),
            DType::I32 => Column::from_i32_buffer(
                read_admitted_buffer(&self.values, self.rows, VALUES, scope)?,
                valid,
            ),
            DType::Datetime => Column::from_datetime_buffer(
                read_admitted_buffer(&self.values, self.rows, VALUES, scope)?,
                valid,
            ),
            DType::Bool => {
                let view = bool_view(&self.values, "bool values are")?;
                require_unchanged(view.len(), self.rows)?;
                let mut sink = scope.sink(VALUES);
                let mut copied = sink.vec::<bool>(view.len()).map_err(pyerr)?;
                for byte in view.iter() {
                    copied.try_push(byte != 0, &mut sink).map_err(pyerr)?;
                }
                let buffer = Buffer::from_admitted(copied, &mut sink).map_err(pyerr)?;
                Column::from_bool_buffer(buffer, valid)
            }
            DType::Utf8 => {
                let scan = self.str_scan.expect("utf8 column carries StrScan");
                let str_buf = read_strings_checked(scan, &valid, scope)?;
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
    let mut total = 0u128;
    let plan = ColumnPlan::admit_budget(state, &mut total, budget)?;
    plan.validate(expected_rows, name)?;
    let mut scope = budget.scope();
    let col = plan.materialize(&mut scope)?;
    scope.commit();
    Ok(col)
}

pub(crate) fn decode_frame(
    state: &Bound<'_, PyDict>,
    continuation: Option<&[u8]>,
    budget: &mut MemoryBudget,
) -> PyResult<DataFrame> {
    {
        let mut total = 0u128;
        // Phase 1a: admit all index, column, and field budgets before any invariant check or copy.
        let mut index_plan = IndexPlan::admit_budget(&entry(state, "index")?, &mut total, budget)?;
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
            budget,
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
            admit_bytes_total(1, name_bytes, "pickle column name", &mut total, budget)?;
            let plan = ColumnPlan::admit_budget(&values, &mut total, budget)?;
            name_objs.push(name_py);
            col_plans.push(plan);
        }

        // Phase 1b: validate all invariants (index, Row height, duplicate names, column
        // shapes/NA bitmaps, and continuation envelope/binding) with zero payload copies.
        index_plan.validate(&mut total, budget)?;
        if continuation.is_none() && index_plan.len() != 1 {
            return Err(malformed("a Row of other than one row"));
        }
        let mut scope = budget.scope();
        let out_names = {
            let mut sink = scope.sink("pickle frame names");
            let mut out_names = sink.vec(width).map_err(pyerr)?;
            let mut seen: volas_core::AdmittedHashSet<String> =
                sink.hash_set(width.min(1024)).map_err(pyerr)?;
            for name_py in &name_objs {
                let name = code_point_copy(name_py, "pickle column name")?;
                if !seen.try_insert(name.clone(), &mut sink).map_err(pyerr)? {
                    return Err(pyerr(VolasError::Value(format!(
                        "duplicate column name \"{name}\""
                    ))));
                }
                out_names.try_push(name, &mut sink).map_err(pyerr)?;
            }
            drop(seen);
            out_names
        };
        let height = index_plan.len();
        for (name, plan) in out_names.as_slice().iter().zip(&col_plans) {
            plan.validate(height, Some(name))?;
        }
        if let Some(record) = continuation {
            let col_meta: Vec<(&str, DType)> = out_names
                .as_slice()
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

        // Phase 2: materialize admitted, validated index and columns.
        let index = index_plan.materialize(&mut scope)?;
        let mut out_columns = {
            let mut sink = scope.sink("pickle frame columns");
            sink.vec(width).map_err(pyerr)?
        };
        for plan in col_plans {
            let col = plan.materialize(&mut scope)?;
            let mut sink = scope.sink("pickle frame columns");
            out_columns.try_push(col, &mut sink).map_err(pyerr)?;
        }
        let frame = DataFrame::from_admitted_parts(out_names, out_columns, index, &mut scope)
            .map_err(pyerr)?;
        scope.commit();
        Ok(frame)
    }
}

#[cfg(test)]
mod credit_tests;
