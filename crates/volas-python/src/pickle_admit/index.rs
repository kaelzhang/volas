use std::cmp::Ordering;

use pyo3::prelude::*;
use pyo3::types::{PyList, PyString};
use volas_core::{datetime::NAT, BudgetScope, Index, IndexKind, MemoryBudget, Tz, Validity};
use volas_directive::live::ContinuationIndexKind;

use super::{
    admit_bytes_total, admit_numpy_bytes, field_count, read_admitted_buffer,
    read_strings_checked, require_unchanged, StrScan,
};
use crate::errors::pyerr;
use crate::numpy_input::NumpyInput;
use crate::pickle::{
    entry, field_list, field_str, malformed, read_count, read_i128, read_i64, require_dict,
    require_str, tz_from_state,
};
use crate::sequence::{code_point_copy, Utf8Counter};

enum IndexPlanKind<'py> {
    Range { start: i64, len: usize },
    IntRange { start: i64, step: i128, len: usize },
    Ready(Index),
    Int64 { array: Bound<'py, PyAny>, len: usize },
    Str { scan: StrScan<'py> },
    Datetime { array: Bound<'py, PyAny>, len: usize, tz_obj: Bound<'py, PyAny>, tz: Option<Tz> },
}

pub(crate) struct IndexPlan<'py> {
    name: Option<String>,
    kind: IndexPlanKind<'py>,
}

impl<'py> IndexPlan<'py> {
    /// Phase 1a: validate structure and admit all index payload bytes to `total` / `budget`
    /// without allocating label storage or running value-invariant checks.
    pub(crate) fn admit_budget(
        state: &Bound<'py, PyAny>,
        total: &mut u128,
        budget: &MemoryBudget,
    ) -> PyResult<Self> {
        let state = require_dict(state, "index")?;
        let kind = field_str(state, "kind")?;
        let kind = kind.to_str()?;
        let expected = match kind {
            "range" | "datetime" => 4,
            "integer_range" => 5,
            "int64" | "str" => 3,
            _ => return Err(malformed("unknown index kind")),
        };
        field_count(state, expected)?;
        let name_val = entry(state, "name")?;
        let name = if name_val.is_none() {
            None
        } else {
            let text = require_str(&name_val, "index name")?;
            let bytes = Utf8Counter::default().count(text)? as u128;
            admit_bytes_total(1, bytes, "pickle index name", total, budget)?;
            Some(code_point_copy(text, "pickle index name")?)
        };
        let kind = match kind {
            "range" => IndexPlanKind::Range {
                start: read_i64(state, "start")?,
                len: read_count(state, "len")?,
            },
            "integer_range" => IndexPlanKind::IntRange {
                start: read_i64(state, "start")?,
                step: read_i128(state, "step")?,
                len: read_count(state, "len")?,
            },
            "int64" => {
                let labels = entry(state, "labels")?;
                let len = NumpyInput::<i64>::inspect(&labels)?
                    .ok_or_else(|| {
                        malformed("pickle index labels must be a one-dimensional array of the declared dtype")
                    })?
                    .len();
                admit_numpy_bytes(len, size_of::<i64>(), total, budget)?;
                IndexPlanKind::Int64 { array: labels, len }
            }
            "str" => {
                let labels = field_list(
                    state,
                    "labels",
                    "index labels",
                    size_of::<usize>(),
                    |item| item.is_exact_instance_of::<PyString>(),
                )?;
                let scan = StrScan::admit(labels, "pickle strings", total, budget)?;
                IndexPlanKind::Str { scan }
            }
            "datetime" => {
                let labels = entry(state, "labels")?;
                let len = NumpyInput::<i64>::inspect(&labels)?
                    .ok_or_else(|| {
                        malformed("pickle datetime labels must be a one-dimensional array of the declared dtype")
                    })?
                    .len();
                admit_numpy_bytes(len, size_of::<i64>(), total, budget)?;
                let tz_obj = entry(state, "tz")?;
                IndexPlanKind::Datetime {
                    array: labels,
                    len,
                    tz_obj,
                    tz: None,
                }
            }
            _ => unreachable!(),
        };
        Ok(Self { name, kind })
    }

    /// Phase 1b: validate index invariants (row limits, monotonicity/duplicates, NaT,
    /// timezone, and unordered hashset budget) without materializing label buffers.
    pub(crate) fn validate(&mut self, total: &mut u128, budget: &mut MemoryBudget) -> PyResult<()> {
        match &mut self.kind {
            IndexPlanKind::Range { start, len } => {
                let idx = Index::new(
                    self.name.clone(),
                    IndexKind::Range {
                        start: *start,
                        len: *len,
                    },
                )
                .map_err(pyerr)?;
                self.kind = IndexPlanKind::Ready(idx);
            }
            IndexPlanKind::IntRange { start, step, len } => {
                let idx = Index::integer_range(self.name.clone(), *start, *step, *len)
                    .map_err(pyerr)?;
                self.kind = IndexPlanKind::Ready(idx);
            }
            IndexPlanKind::Ready(_) => {}
            IndexPlanKind::Int64 { array, len } => {
                volas_core::admit_rows(*len).map_err(pyerr)?;
                let view = NumpyInput::<i64>::inspect(array)?
                    .ok_or_else(|| {
                        malformed("pickle index labels must be a one-dimensional array of the declared dtype")
                    })?;
                require_unchanged(view.len(), *len)?;
                let order = match view.as_slice() {
                    Some(slice) => scan_order(slice.iter().copied()),
                    None => scan_order(view.iter()),
                };
                match order {
                    LabelScan::Monotonic => {}
                    LabelScan::AdjacentDuplicate => {
                        let mut scope = budget.scope();
                        let mut sink = scope.sink("pickle index validation");
                        Index::validate_i64_slice(&[0, 0], &mut sink).map_err(pyerr)?;
                    }
                    LabelScan::Unordered => {
                        let table = {
                            use volas_core::materialization::{AllocLayout, HashSetLayout};
                            HashSetLayout::<&i64>::new(*len)
                                .exact_bytes()
                                .map_err(pyerr)?
                        };
                        let peak = total.checked_add(table).ok_or_else(|| {
                            pyerr(volas_core::materialization::capacity_overflow(
                                "index label uniqueness table",
                            ))
                        })?;
                        let _table = crate::frame_budget::reserve_in_budget(
                            budget,
                            *len,
                            peak,
                            "index label uniqueness table",
                        )?;
                    }
                }
            }
            IndexPlanKind::Str { scan } => {
                volas_core::admit_rows(scan.len).map_err(pyerr)?;
                require_unchanged(scan.list.len(), scan.len)?;
                match scan_str_order(&scan.list)? {
                    LabelScan::Monotonic => {}
                    LabelScan::AdjacentDuplicate => {
                        let mut scope = budget.scope();
                        let mut sink = scope.sink("pickle index validation");
                        Index::validate_str_slice(&["a", "a"], &mut sink).map_err(pyerr)?;
                    }
                    LabelScan::Unordered => {
                        let table = {
                            use volas_core::materialization::{AllocLayout, HashSetLayout};
                            HashSetLayout::<&str>::new(scan.len)
                                .exact_bytes()
                                .map_err(pyerr)?
                        };
                        let peak = total.checked_add(table).ok_or_else(|| {
                            pyerr(volas_core::materialization::capacity_overflow(
                                "index label uniqueness table",
                            ))
                        })?;
                        let _table = crate::frame_budget::reserve_in_budget(
                            budget,
                            scan.len,
                            peak,
                            "index label uniqueness table",
                        )?;
                    }
                }
            }
            IndexPlanKind::Datetime {
                array,
                len,
                tz_obj,
                tz,
            } => {
                volas_core::admit_rows(*len).map_err(pyerr)?;
                let parsed_tz = tz_from_state(tz_obj.py(), tz_obj)?;
                let view = NumpyInput::<i64>::inspect(array)?
                    .ok_or_else(|| {
                        malformed("pickle datetime labels must be a one-dimensional array of the declared dtype")
                    })?;
                require_unchanged(view.len(), *len)?;
                let invalid = match view.as_slice() {
                    Some(slice) => first_invalid_datetime(slice.iter().copied()),
                    None => first_invalid_datetime(view.iter()),
                };
                if let Some(witness) = invalid {
                    let mut scope = budget.scope();
                    let mut sink = scope.sink("pickle index validation");
                    Index::validate_datetime_slice(&witness, &parsed_tz, &mut sink).map_err(pyerr)?;
                }
                *tz = Some(parsed_tz);
            }
        }
        Ok(())
    }

    pub(crate) fn len(&self) -> usize {
        match &self.kind {
            IndexPlanKind::Range { len, .. } | IndexPlanKind::IntRange { len, .. } => *len,
            IndexPlanKind::Ready(idx) => idx.len(),
            IndexPlanKind::Int64 { len, .. } | IndexPlanKind::Datetime { len, .. } => *len,
            IndexPlanKind::Str { scan } => scan.len,
        }
    }

    pub(crate) fn index_kind(&self) -> ContinuationIndexKind {
        match &self.kind {
            IndexPlanKind::Range { .. } | IndexPlanKind::IntRange { .. } => {
                ContinuationIndexKind::Range
            }
            IndexPlanKind::Ready(idx) => match idx.kind() {
                IndexKind::Range { .. } | IndexKind::IntRange(_) => ContinuationIndexKind::Range,
                IndexKind::Int64(_) => ContinuationIndexKind::Int64,
                IndexKind::Str(_) => ContinuationIndexKind::Str,
                IndexKind::Datetime(_, _) => ContinuationIndexKind::Datetime,
            },
            IndexPlanKind::Int64 { .. } => ContinuationIndexKind::Int64,
            IndexPlanKind::Str { .. } => ContinuationIndexKind::Str,
            IndexPlanKind::Datetime { .. } => ContinuationIndexKind::Datetime,
        }
    }

    pub(crate) fn name_str(&self) -> Option<&str> {
        self.name.as_deref()
    }

    pub(crate) fn tz_name(&self) -> Option<String> {
        match &self.kind {
            IndexPlanKind::Datetime { tz: Some(tz), .. } => Some(tz.name()),
            IndexPlanKind::Ready(idx) => match idx.kind() {
                IndexKind::Datetime(_, tz) => Some(tz.name()),
                _ => None,
            },
            _ => None,
        }
    }

    /// Phase 2: materialize the admitted, validated index into physical Rust storage.
    pub(crate) fn materialize(self, scope: &mut BudgetScope<'_>) -> PyResult<Index> {
        let kind = match self.kind {
            IndexPlanKind::Ready(idx) => return Ok(idx),
            IndexPlanKind::Range { start, len } => IndexKind::Range { start, len },
            IndexPlanKind::IntRange { start, step, len } => {
                return Index::integer_range(self.name, start, step, len).map_err(pyerr);
            }
            IndexPlanKind::Int64 { array, len } => {
                let labels =
                    read_admitted_buffer::<i64>(&array, len, "pickle index labels", scope)?;
                IndexKind::Int64(labels)
            }
            IndexPlanKind::Str { scan } => {
                let labels = read_strings_checked(scan, &Validity::dense(), scope)?;
                IndexKind::Str(labels)
            }
            IndexPlanKind::Datetime {
                array,
                len,
                tz_obj,
                tz,
            } => {
                let tz = match tz {
                    Some(tz) => tz,
                    None => tz_from_state(tz_obj.py(), &tz_obj)?,
                };
                let labels =
                    read_admitted_buffer::<i64>(&array, len, "pickle datetime labels", scope)?;
                IndexKind::Datetime(labels, tz)
            }
        };
        Index::new_in(self.name, kind, &mut scope.sink("index label uniqueness table")).map_err(pyerr)
    }
}

#[cfg(test)]
pub(crate) fn read_index(state: &Bound<'_, PyAny>, budget: &mut MemoryBudget) -> PyResult<Index> {
    let mut total = 0u128;
    let mut plan = IndexPlan::admit_budget(state, &mut total, budget)?;
    plan.validate(&mut total, budget)?;
    let mut scope = budget.scope();
    let idx = plan.materialize(&mut scope)?;
    scope.commit();
    Ok(idx)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LabelScan {
    Monotonic,
    AdjacentDuplicate,
    Unordered,
}

fn scan_order<T: Ord>(mut labels: impl Iterator<Item = T>) -> LabelScan {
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

fn code_point_order(a: &Bound<'_, PyString>, b: &Bound<'_, PyString>) -> Ordering {
    // SAFETY: two live `str` objects borrowed for the call; the comparison runs no Python code.
    let order = unsafe { pyo3::ffi::PyUnicode_Compare(a.as_ptr(), b.as_ptr()) };
    order.cmp(&0)
}

fn scan_str_order(list: &Bound<'_, PyList>) -> PyResult<LabelScan> {
    let mut iter = list.iter();
    let Some(first) = iter.next() else {
        return Ok(LabelScan::Monotonic);
    };
    let mut prev = first
        .cast_into_exact::<PyString>()
        .map_err(|_| malformed("state mutated while unpickling"))?;
    let (mut inc, mut dec) = (true, true);
    for item in iter {
        let cur = item
            .cast_into_exact::<PyString>()
            .map_err(|_| malformed("state mutated while unpickling"))?;
        match code_point_order(&prev, &cur) {
            Ordering::Equal => return Ok(LabelScan::AdjacentDuplicate),
            Ordering::Less => dec = false,
            Ordering::Greater => inc = false,
        }
        if !inc && !dec {
            return Ok(LabelScan::Unordered);
        }
        prev = cur;
    }
    Ok(LabelScan::Monotonic)
}

/// A minimal 1- or 2-element witness when `labels` violates strict datetime order or holds `NaT`.
/// Reports `NaT` even if it appears after an earlier duplicate/decreasing pair.
fn first_invalid_datetime(mut labels: impl Iterator<Item = i64>) -> Option<Vec<i64>> {
    let mut prev = labels.next()?;
    if prev == NAT {
        return Some(vec![NAT]);
    }
    let mut order_err: Option<(i64, i64)> = None;
    for cur in labels {
        if cur == NAT {
            return Some(vec![NAT]);
        }
        if order_err.is_none() && prev >= cur {
            order_err = Some((prev, cur));
        }
        prev = cur;
    }
    order_err.map(|(a, b)| vec![a, b])
}
