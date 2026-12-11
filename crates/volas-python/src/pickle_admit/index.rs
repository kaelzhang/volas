use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use volas_core::{datetime::NAT, DType, Index, IndexKind, Tz};
use volas_time::{AggSpec, FormingBar};

use super::{
    materialize_plain, materialize_str_buffer, require_unchanged, scan_order, scan_str_sequence,
    LabelScan, NumpyView, PickleBudget, StrScan,
};
use crate::errors::pyerr;
use crate::pickle::{entry, malformed, read_count, read_i128, read_i64, tz_from_state};
use crate::sequence::Utf8Counter;

enum IndexPlanKind<'py> {
    Ready(Index),
    Int64 { name: Option<Bound<'py, PyString>>, array: Bound<'py, PyAny>, len: usize },
    Str { name: Option<Bound<'py, PyString>>, scan: StrScan<'py> },
    Datetime { name: Option<Bound<'py, PyString>>, array: Bound<'py, PyAny>, len: usize, tz: Tz },
}

fn owned_opt_str(name: Option<Bound<'_, PyString>>) -> PyResult<Option<String>> {
    name.map(|s| Ok(s.to_str()?.to_owned())).transpose()
}

/// A pickled index validated and charged to [`PickleBudget`] before copying its labels.
pub(crate) struct IndexPlan<'py> {
    kind: IndexPlanKind<'py>,
    extra_fields: bool,
}

impl<'py> IndexPlan<'py> {
    pub(crate) fn admit(state: &Bound<'py, PyAny>, budget: &mut PickleBudget) -> PyResult<Self> {
        let state = state.cast_exact::<PyDict>()?;
        let name: Option<Bound<'py, PyString>> = entry(state, "name")?.extract()?;
        if let Some(n) = &name {
            budget.charge(1, Utf8Counter::default().count(n)? as u128, "index name")?;
        }
        let kind_py: Bound<'py, PyString> = entry(state, "kind")?.extract()?;
        let kind = kind_py.to_str()?;
        let expected_fields = match kind {
            "range" | "datetime" => 4,
            "integer_range" => 5,
            "int64" | "str" => 3,
            other => return Err(malformed(&format!("index kind {other:?}"))),
        };
        let extra_fields = state.len() != expected_fields;
        let plan_kind = match kind {
            "range" => {
                let idx = Index::new(
                    owned_opt_str(name)?,
                    IndexKind::Range {
                        start: read_i64(state, "start")?,
                        len: read_count(state, "len")?,
                    },
                )
                .map_err(pyerr)?;
                IndexPlanKind::Ready(idx)
            }
            "integer_range" => {
                let idx = Index::integer_range(
                    owned_opt_str(name)?,
                    read_i64(state, "start")?,
                    read_i128(state, "step")?,
                    read_count(state, "len")?,
                )
                .map_err(pyerr)?;
                IndexPlanKind::Ready(idx)
            }
            "int64" => {
                let array = entry(state, "labels")?;
                let view = NumpyView::<i64>::inspect(&array)?
                    .ok_or_else(|| malformed("the index labels are not a 1-D int64 array"))?;
                let len = view.len();
                budget.charge(len, len as u128 * 8, "NumPy values")?;
                volas_core::admit_rows(len).map_err(pyerr)?;
                let order = match view.as_slice() {
                    Some(labels) => scan_order(labels.iter().copied()),
                    None => scan_order(view.iter()),
                };
                match order {
                    LabelScan::Monotonic => {}
                    LabelScan::AdjacentDuplicate => {
                        Index::new(None, IndexKind::Int64(vec![0, 0].into())).map_err(pyerr)?;
                    }
                    LabelScan::Unordered => {
                        budget.check_additional(
                            len,
                            volas_core::hashset_table_bytes::<&i64>(len),
                            "index label uniqueness table",
                        )?;
                    }
                }
                IndexPlanKind::Int64 { name, array, len }
            }
            "str" => {
                let (scan, order) = scan_str_sequence(entry(state, "labels")?, "index labels", true, budget)?;
                volas_core::admit_rows(scan.len).map_err(pyerr)?;
                match order {
                    LabelScan::Monotonic => {}
                    LabelScan::AdjacentDuplicate => {
                        Index::new(None, IndexKind::Str(["a", "a"].into_iter().collect())).map_err(pyerr)?;
                    }
                    LabelScan::Unordered => {
                        budget.check_additional(
                            scan.len,
                            volas_core::hashset_table_bytes::<&str>(scan.len),
                            "index label uniqueness table",
                        )?;
                    }
                }
                IndexPlanKind::Str { name, scan }
            }
            "datetime" => {
                // A dict lookup can run a colliding key's `__eq__`, and parsing a zone runs
                // Python: both happen while no view of the labels' buffer is alive. The
                // labels are charged before the zone is parsed, then viewed again to scan.
                let array = entry(state, "labels")?;
                let tz_state = entry(state, "tz")?;
                let len = NumpyView::<i64>::inspect(&array)?
                    .ok_or_else(|| malformed("the index labels are not a 1-D int64 array"))?
                    .len();
                budget.charge(len, len as u128 * 8, "NumPy values")?;
                volas_core::admit_rows(len).map_err(pyerr)?;
                let tz = tz_from_state(state.py(), &tz_state)?;
                let view = NumpyView::<i64>::inspect(&array)?
                    .ok_or_else(|| malformed("the index labels are not a 1-D int64 array"))?;
                require_unchanged(view.len(), len)?;
                let bad = match view.as_slice() {
                    Some(labels) => first_invalid_datetime(labels.iter().copied()),
                    None => first_invalid_datetime(view.iter()),
                };
                if let Some(first_bad) = bad {
                    Index::new(None, IndexKind::Datetime(first_bad.into(), tz.clone()))
                        .map_err(pyerr)?;
                }
                IndexPlanKind::Datetime { name, array, len, tz }
            }
            other => return Err(malformed(&format!("index kind {other:?}"))),
        };
        Ok(IndexPlan { kind: plan_kind, extra_fields })
    }

    pub(crate) fn check_fields(&self) -> PyResult<()> {
        if self.extra_fields {
            return Err(malformed("invalid index record fields"));
        }
        Ok(())
    }

    pub(crate) fn len(&self) -> usize {
        match &self.kind {
            IndexPlanKind::Ready(idx) => idx.len(),
            IndexPlanKind::Int64 { len, .. } | IndexPlanKind::Datetime { len, .. } => *len,
            IndexPlanKind::Str { scan, .. } => scan.len,
        }
    }

    /// Validate the main frame's period labels without copying them.
    pub(crate) fn admit_tf_labels(&self, time_frame: volas_time::TimeFrame) -> PyResult<Option<(&Tz, Option<i64>)>> {
        match &self.kind {
            IndexPlanKind::Datetime { array, len, tz, .. } => {
                let view = NumpyView::<i64>::inspect(array)?
                    .ok_or_else(|| malformed("the index labels are not a 1-D int64 array"))?;
                require_unchanged(view.len(), *len)?;
                Ok(Some((tz, FormingBar::admit_labels(time_frame, tz, view.iter()).map_err(pyerr)?)))
            }
            _ => Ok(None),
        }
    }

    /// Validate this index as an open time-frame period's timestamps without copying.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit_open_timestamps(
        &self,
        spec: &AggSpec,
        data_names: &[String],
        data_dtypes: &[DType],
        main_tz: &Tz,
        time_frame: volas_time::TimeFrame,
        forming: Option<i64>,
        open_names: &[String],
        open_dtypes: &[DType],
    ) -> PyResult<()> {
        match &self.kind {
            IndexPlanKind::Datetime { array, len, tz, .. } => {
                let view = NumpyView::<i64>::inspect(array)?
                    .ok_or_else(|| malformed("the index labels are not a 1-D int64 array"))?;
                require_unchanged(view.len(), *len)?;
                let meta = volas_time::RestoredOpenMeta {
                    spec,
                    data_names,
                    data_dtypes,
                    main_tz,
                    time_frame,
                    forming_key: forming,
                    open_names,
                    open_dtypes,
                    open_tz: Some(tz),
                };
                FormingBar::admit_restored_open_meta(&meta, view.iter()).map_err(pyerr)
            }
            _ => {
                let meta = volas_time::RestoredOpenMeta {
                    spec,
                    data_names,
                    data_dtypes,
                    main_tz,
                    time_frame,
                    forming_key: forming,
                    open_names,
                    open_dtypes,
                    open_tz: None,
                };
                FormingBar::admit_restored_open_meta(&meta, std::iter::empty()).map_err(pyerr)
            }
        }
    }

    pub(crate) fn materialize(self) -> PyResult<Index> {
        self.check_fields()?;
        match self.kind {
            IndexPlanKind::Ready(idx) => Ok(idx),
            IndexPlanKind::Int64 { name, array, len } => {
                let labels = materialize_plain::<i64>(&array, len, "the index labels", "int64")?;
                Index::new(owned_opt_str(name)?, IndexKind::Int64(labels.into())).map_err(pyerr)
            }
            IndexPlanKind::Str { name, scan } => {
                let labels = materialize_str_buffer(scan)?;
                Index::new(owned_opt_str(name)?, IndexKind::Str(labels)).map_err(pyerr)
            }
            IndexPlanKind::Datetime { name, array, len, tz, .. } => {
                let labels = materialize_plain::<i64>(&array, len, "the index labels", "int64")?;
                Index::new(owned_opt_str(name)?, IndexKind::Datetime(labels.into(), tz)).map_err(pyerr)
            }
        }
    }
}

/// A minimal 1- or 2-element witness when `labels` violates strict datetime order or holds `NaT`.
fn first_invalid_datetime(mut labels: impl Iterator<Item = i64>) -> Option<Vec<i64>> {
    let mut prev = labels.next()?;
    if prev == NAT {
        return Some(vec![NAT]);
    }
    for cur in labels {
        if cur == NAT || prev >= cur {
            return Some(vec![prev, cur]);
        }
        prev = cur;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::exceptions::PyMemoryError;

    #[test]
    fn unordered_int64_index_checks_hashset_budget_while_monotonic_skips_it() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let make_idx = |vals: Vec<i64>| {
                let d = PyDict::new(py);
                d.set_item("name", py.None()).unwrap();
                d.set_item("kind", "int64").unwrap();
                d.set_item("labels", crate::numpy_array::from_vec(py, vals).unwrap()).unwrap();
                d
            };
            let n = 100usize;
            let data_bytes = (n * 8) as u128;
            let host = u128::from(volas_core::host_memory());
            // Leave room for label storage (800 B) but not for the temporary HashSet (1152 B).
            let mut budget_unord = PickleBudget { used: host - data_bytes - 100, ..PickleBudget::new() };
            let unord_vals: Vec<i64> = (0..n as i64).step_by(2).chain((1..n as i64).step_by(2)).collect();
            let err = IndexPlan::admit(make_idx(unord_vals).as_any(), &mut budget_unord)
                .err()
                .expect("unordered int64 index exceeding hashset budget must fail");
            assert!(err.is_instance_of::<PyMemoryError>(py));

            // Strictly increasing index needs no HashSet, so the same tight budget admits it.
            let mut budget_mono = PickleBudget { used: host - data_bytes - 100, ..PickleBudget::new() };
            let mono_vals: Vec<i64> = (0..n as i64).collect();
            assert!(IndexPlan::admit(make_idx(mono_vals).as_any(), &mut budget_mono).is_ok());
        });
    }
}

