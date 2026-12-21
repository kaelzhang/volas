use std::cmp::Ordering;

use pyo3::prelude::*;
use pyo3::types::{PyList, PyString};
use volas_core::budget::{capacity_overflow, HeldString, MemoryBudget, MemoryReservation};
use volas_core::{datetime::NAT, Index, IndexKind, Tz, Validity};
use volas_directive::live::ContinuationIndexKind;

use super::{
    admit_numpy_bytes, field_count, read_funded_buffer, read_strings_checked, require_unchanged,
    StrScan,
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
    name: Option<HeldString>,
    kind: IndexPlanKind<'py>,
}

fn hash_set_table_bytes<T>(len: usize) -> PyResult<u128> {
    if len == 0 {
        return Ok(0);
    }
    let buckets = (len as u128)
        .saturating_mul(8)
        .div_ceil(7)
        .max(8)
        .checked_next_power_of_two()
        .ok_or_else(|| pyerr(capacity_overflow("index label uniqueness table")))?;
    let stride = (size_of::<T>() as u128).saturating_add(1);
    buckets
        .checked_mul(stride)
        .ok_or_else(|| pyerr(capacity_overflow("index label uniqueness table")))
}

impl<'py> IndexPlan<'py> {
    /// Phase 1a: validate structure and admit all index payload bytes onto the
    /// single live `res` without allocating label storage or running value-invariant checks.
    pub(crate) fn admit_budget(
        state: &Bound<'py, PyAny>,
        res: &mut MemoryReservation,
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
            res.try_grow(bytes, "pickle index name").map_err(pyerr)?;
            let raw = code_point_copy(text, "pickle index name")?;
            let cap = raw.capacity() as u64;
            if u128::from(cap) > bytes {
                res.try_grow(u128::from(cap) - bytes, "pickle index name")
                    .map_err(pyerr)?;
            }
            let carved = res.carve_retained(cap, "pickle index name").map_err(pyerr)?;
            Some(HeldString::try_from_reservation(raw, carved).map_err(pyerr)?)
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
                        malformed(
                            "pickle index labels must be a one-dimensional array of the declared dtype",
                        )
                    })?
                    .len();
                admit_numpy_bytes(len, size_of::<i64>(), res)?;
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
                let scan = StrScan::admit(labels, "pickle strings", res)?;
                IndexPlanKind::Str { scan }
            }
            "datetime" => {
                let labels = entry(state, "labels")?;
                let len = NumpyInput::<i64>::inspect(&labels)?
                    .ok_or_else(|| {
                        malformed(
                            "pickle datetime labels must be a one-dimensional array of the declared dtype",
                        )
                    })?
                    .len();
                admit_numpy_bytes(len, size_of::<i64>(), res)?;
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
    pub(crate) fn validate(
        &mut self,
        res: &mut MemoryReservation,
        budget: &MemoryBudget,
    ) -> PyResult<()> {
        match &mut self.kind {
            IndexPlanKind::Range { start, len } => {
                let idx = Index::new(
                    None,
                    IndexKind::Range {
                        start: *start,
                        len: *len,
                    },
                )
                .map_err(pyerr)?
                .with_held_name(self.name.take())
                .map_err(pyerr)?;
                self.kind = IndexPlanKind::Ready(idx);
            }
            IndexPlanKind::IntRange { start, step, len } => {
                let idx = Index::integer_range(None, *start, *step, *len)
                    .map_err(pyerr)?
                    .with_held_name(self.name.take())
                    .map_err(pyerr)?;
                self.kind = IndexPlanKind::Ready(idx);
            }
            IndexPlanKind::Ready(_) => {}
            IndexPlanKind::Int64 { array, len } => {
                volas_core::admit_rows(*len).map_err(pyerr)?;
                let view = NumpyInput::<i64>::inspect(array)?.ok_or_else(|| {
                    malformed(
                        "pickle index labels must be a one-dimensional array of the declared dtype",
                    )
                })?;
                require_unchanged(view.len(), *len)?;
                let order = match view.as_slice() {
                    Some(slice) => scan_order(slice.iter().copied()),
                    None => scan_order(view.iter()),
                };
                match order {
                    LabelScan::Monotonic => {}
                    LabelScan::AdjacentDuplicate => {
                        Index::validate_i64_slice_funded(&[0, 0], budget).map_err(pyerr)?;
                    }
                    LabelScan::Unordered => {
                        let table = hash_set_table_bytes::<&i64>(*len)?;
                        res.try_grow(table, "index label uniqueness table")
                            .map_err(pyerr)?;
                        res.shrink(table.min(u64::MAX as u128) as u64);
                    }
                }
            }
            IndexPlanKind::Str { scan } => {
                volas_core::admit_rows(scan.len).map_err(pyerr)?;
                require_unchanged(scan.list.len(), scan.len)?;
                match scan_str_order(&scan.list)? {
                    LabelScan::Monotonic => {}
                    LabelScan::AdjacentDuplicate => {
                        Index::validate_str_slice_funded(&["a", "a"], budget).map_err(pyerr)?;
                    }
                    LabelScan::Unordered => {
                        let table = hash_set_table_bytes::<&str>(scan.len)?;
                        res.try_grow(table, "index label uniqueness table")
                            .map_err(pyerr)?;
                        res.shrink(table.min(u64::MAX as u128) as u64);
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
                let view = NumpyInput::<i64>::inspect(array)?.ok_or_else(|| {
                    malformed(
                        "pickle datetime labels must be a one-dimensional array of the declared dtype",
                    )
                })?;
                require_unchanged(view.len(), *len)?;
                let invalid = match view.as_slice() {
                    Some(slice) => first_invalid_datetime(slice.iter().copied()),
                    None => first_invalid_datetime(view.iter()),
                };
                if let Some(witness) = invalid {
                    Index::validate_datetime_slice_funded(&witness, budget).map_err(pyerr)?;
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
        match &self.kind {
            IndexPlanKind::Ready(idx) => idx.name(),
            _ => self.name.as_deref(),
        }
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

    /// Phase 2: materialize the admitted, validated index by carving retained
    /// holds directly from the live `res`.
    pub(crate) fn materialize(
        self,
        res: &mut MemoryReservation,
        budget: &MemoryBudget,
    ) -> PyResult<Index> {
        let kind = match self.kind {
            IndexPlanKind::Ready(idx) => return Ok(idx),
            IndexPlanKind::Range { start, len } => IndexKind::Range { start, len },
            IndexPlanKind::IntRange { start, step, len } => {
                return Index::integer_range(None, start, step, len)
                    .map_err(pyerr)?
                    .with_held_name(self.name)
                    .map_err(pyerr);
            }
            IndexPlanKind::Int64 { array, len } => {
                let labels = read_funded_buffer::<i64>(&array, len, "pickle index labels", res)?;
                IndexKind::Int64(labels)
            }
            IndexPlanKind::Str { scan } => {
                let labels = read_strings_checked(scan, &Validity::dense(), res)?;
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
                    read_funded_buffer::<i64>(&array, len, "pickle datetime labels", res)?;
                IndexKind::Datetime(labels, tz)
            }
        };
        Index::new_funded(None, kind, budget)
            .map_err(pyerr)?
            .with_held_name(self.name)
            .map_err(pyerr)
    }
}

#[cfg(test)]
pub(crate) fn read_index(state: &Bound<'_, PyAny>, budget: &mut MemoryBudget) -> PyResult<Index> {
    let mut res = budget.try_reserve(0, "pickle index labels").map_err(pyerr)?;
    let mut plan = IndexPlan::admit_budget(state, &mut res)?;
    plan.validate(&mut res, budget)?;
    plan.materialize(&mut res, budget)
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
