//! Two-phase (plan -> materialize) admission for pickled `DataFrame` continuations:
//! `origin`, `lead` rows, carried state words (`state`, `state_before_last`,
//! `checkpoint.state`) and `checkpoint.raw` columns. Every payload validates its
//! invariants and charges the shared [`PickleBudget`] before copying.

use std::collections::{HashMap, HashSet};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use volas_core::{Checkpoint, Column, ComputedContinuation, DType, StateWords, VolasError};

use crate::coerce::numpy_input;
use crate::pickle::{entry, error_from_state, malformed};
use crate::pickle_admit::{inspect_plain, materialize_plain, ColumnPlan, PickleBudget};
use crate::sequence::sequence_iter;

/// The largest integer a float64 state word represents without rounding (`2^53`).
const F64_EXACT_INT: u64 = 1u64 << 53;

/// Check that `(origin, height)` fits absolute row addressing and, when the frame
/// carries cached directives, the float64-exact row limit (`2^53`).
pub(crate) fn admit_origin_range(origin: usize, height: usize, carried: bool) -> PyResult<usize> {
    let refuse = || {
        PyValueError::new_err(format!(
            "the frame's continuation is not its own: {height} rows at position {origin}"
        ))
    };
    let end = origin.checked_add(height).ok_or_else(refuse)?;
    if carried && (end as u64) > F64_EXACT_INT {
        return Err(refuse());
    }
    Ok(end)
}

/// Whether two dtypes share a lossless history-join supertype (matches `Column::join_dtype`).
fn dtypes_joinable(a: DType, b: DType) -> bool {
    a == b || ((a.is_numeric() || a == DType::Bool) && (b.is_numeric() || b == DType::Bool))
}

enum StateWordsPlan<'py> {
    Deferred { array: Bound<'py, PyAny>, len: usize },
    Ready(Vec<f64>),
}

impl<'py> StateWordsPlan<'py> {
    /// Admit state words against `node`: regular contiguous arrays are checked in place
    /// with zero copy; non-regular arrays check the budget before gathering.
    fn admit(
        array: Bound<'py, PyAny>,
        node: &volas_directive::Ast,
        field: &str,
        column: &str,
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let (len, regular) = inspect_plain::<f64>(&array)?
            .ok_or_else(|| malformed("the state words are not a 1-D float64 array"))?;
        let bytes = len as u128 * 8;
        let refuse = || {
            PyValueError::new_err(format!(
                "the frame's continuation is not its own: \"{field}\" of the cached column \"{column}\""
            ))
        };
        if regular {
            let admitted = numpy_input::<f64>(&array)?
                .expect("inspected as regular 1-D float64 array");
            if !volas_directive::exec::admits_state(node, admitted.values()) {
                return Err(refuse());
            }
            budget.charge(len, bytes, "pickled state words")?;
            Ok(StateWordsPlan::Deferred { array, len })
        } else {
            budget.check_additional(len, bytes, "pickled state words")?;
            let words = materialize_plain::<f64>(&array, len, "the state words", "float64")?;
            if !volas_directive::exec::admits_state(node, &words) {
                return Err(refuse());
            }
            budget.charge(len, bytes, "pickled state words")?;
            Ok(StateWordsPlan::Ready(words))
        }
    }

    fn materialize(self) -> PyResult<Vec<f64>> {
        match self {
            StateWordsPlan::Ready(words) => Ok(words),
            StateWordsPlan::Deferred { array, len } => {
                materialize_plain::<f64>(&array, len, "the state words", "float64")
            }
        }
    }
}

/// Admitted `checkpoint.raw` columns ready for Phase-2 materialization.
struct RawPlan<'py>(Vec<(String, ColumnPlan<'py>)>);

impl<'py> RawPlan<'py> {
    fn admit(
        state: &Bound<'py, PyAny>,
        node: &volas_directive::Ast,
        has_state: bool,
        column: &str,
        max_rows: usize,
        data_dtypes: &HashMap<&str, DType>,
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let refuse = || {
            PyValueError::new_err(format!(
                "the frame's continuation is not its own: \"checkpoint.raw\" of the cached column \"{column}\""
            ))
        };
        let mut items = sequence_iter(state)?;
        if has_state {
            return match items.next() {
                None => Ok(RawPlan(Vec::new())),
                Some(item) => {
                    let _ = item?;
                    Err(refuse())
                }
            };
        }
        let Some(mut expected) = volas_directive::exec::checkpoint_raw_columns(node) else {
            return Err(refuse());
        };
        // Pass A: admit the exact column-name set before unpacking any column tuple.
        let mut pairs = Vec::with_capacity(expected.len());
        for pair in items {
            let (name, col) = pair?.extract::<(String, Bound<'py, PyAny>)>()?;
            if !expected.remove(&name) || !data_dtypes.contains_key(name.as_str()) {
                return Err(refuse());
            }
            pairs.push((name, col));
        }
        if !expected.is_empty() {
            return Err(refuse());
        }
        // Pass B: inspect heights, dtypes and charge the cumulative budget before copying.
        let mut planned = Vec::with_capacity(pairs.len());
        let mut common_len: Option<usize> = None;
        for (name, col_obj) in pairs {
            let target_dtype = data_dtypes[name.as_str()];
            let plan = ColumnPlan::inspect(&col_obj, Some(&name), None, budget)?;
            if plan.len() > max_rows
                || common_len.is_some_and(|n| n != plan.len())
                || !dtypes_joinable(plan.dtype(), target_dtype)
            {
                return Err(refuse());
            }
            common_len = Some(plan.len());
            planned.push((name, plan));
        }
        Ok(RawPlan(planned))
    }

    fn materialize(self) -> PyResult<Vec<(String, Column)>> {
        self.0.into_iter().map(|(name, col)| Ok((name, col.materialize()?))).collect()
    }
}

/// Admitted `lead` `(name, column)` pairs ready for Phase-2 materialization.
pub(crate) struct LeadPlan<'py>(Vec<(String, ColumnPlan<'py>)>);

impl<'py> LeadPlan<'py> {
    pub(crate) fn admit(
        state: &Bound<'py, PyAny>,
        origin: usize,
        data_dtypes: &HashMap<&str, DType>,
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let mut seen = HashSet::with_capacity(data_dtypes.len());
        let mut planned = Vec::new();
        let mut lead_rows: Option<usize> = None;
        for pair in sequence_iter(state)? {
            let (name, col_obj) = pair?.extract::<(String, Bound<'py, PyAny>)>()?;
            let Some(&target_dtype) = data_dtypes.get(name.as_str()) else {
                return Err(PyValueError::new_err(format!(
                    "the frame's continuation is not its own: rows of \"{name}\" before row 0"
                )));
            };
            if !seen.insert(name.clone()) {
                return Err(PyValueError::new_err(format!(
                    "the frame's continuation is not its own: rows of \"{name}\" before row 0"
                )));
            }
            let plan = ColumnPlan::inspect(&col_obj, Some(&name), None, budget)?;
            match lead_rows {
                None => {
                    if plan.len() > origin {
                        return Err(PyValueError::new_err(format!(
                            "the frame's continuation is not its own: {} rows before row 0, at position {origin}",
                            plan.len()
                        )));
                    }
                    lead_rows = Some(plan.len());
                }
                Some(rows) if plan.len() != rows => {
                    return Err(PyValueError::new_err(format!(
                        "the frame's continuation is not its own: rows of \"{name}\" before row 0"
                    )));
                }
                Some(_) => {}
            }
            if !dtypes_joinable(plan.dtype(), target_dtype) {
                return Err(PyValueError::new_err(format!(
                    "the frame's continuation is not its own: \"lead\" rows of \"{name}\": {} and {} values have no common dtype",
                    plan.dtype(),
                    target_dtype
                )));
            }
            planned.push((name, plan));
        }
        Ok(LeadPlan(planned))
    }

    pub(crate) fn materialize(self) -> PyResult<Vec<(String, Column)>> {
        self.0.into_iter().map(|(name, col)| Ok((name, col.materialize()?))).collect()
    }
}

struct CheckpointPlan<'py> {
    at: usize,
    state: Option<StateWordsPlan<'py>>,
    raw: RawPlan<'py>,
}

/// An admitted cached directive column's continuation, ready to materialize.
pub(crate) struct ComputedPlan<'py> {
    name: String,
    valid_rows: usize,
    since: usize,
    first_present: Option<usize>,
    state: Option<(usize, StateWordsPlan<'py>)>,
    state_before_last: Option<StateWordsPlan<'py>>,
    checkpoint: Option<CheckpointPlan<'py>>,
    lost: Option<VolasError>,
}

impl<'py> ComputedPlan<'py> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit(
        state: &Bound<'py, PyDict>,
        name: String,
        node: &volas_directive::Ast,
        height: usize,
        origin: usize,
        held_end: usize,
        data_dtypes: &HashMap<&str, DType>,
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let refuse = |why: String| {
            PyValueError::new_err(format!("the frame's continuation is not its own: {why}"))
        };
        let field = |what: &str| refuse(format!("\"{what}\" of the cached column \"{name}\""));

        let valid_rows: usize = entry(state, "valid_rows")?.extract()?;
        let since: usize = entry(state, "since")?.extract()?;
        let first_present: Option<usize> = entry(state, "first_present")?.extract()?;
        let lost = entry(state, "lost")?
            .extract::<Option<(String, String)>>()?
            .map(error_from_state)
            .transpose()?;

        if valid_rows > height || since > origin {
            return Err(refuse(format!("the cached column \"{name}\"")));
        }
        let end = origin + valid_rows;

        let carried_raw: Option<(usize, Bound<'py, PyAny>)> = entry(state, "state")?.extract()?;
        let before_raw = entry(state, "state_before_last")?;
        let has_before = !before_raw.is_none();
        let described = carried_raw.as_ref().is_none_or(|(at, _)| (origin..end).contains(at));
        let earlier = !has_before || carried_raw.as_ref().is_some_and(|(at, _)| *at > origin);
        if !(described && earlier) {
            return Err(refuse(format!("the carried state of \"{name}\"")));
        }
        if first_present.is_some_and(|at| at < since || at >= held_end) {
            return Err(field("first_present"));
        }

        let carried = carried_raw
            .map(|(at, arr)| Ok::<_, PyErr>((at, StateWordsPlan::admit(arr, node, "state", &name, budget)?)))
            .transpose()?;
        let state_before_last = has_before
            .then(|| StateWordsPlan::admit(before_raw, node, "state_before_last", &name, budget))
            .transpose()?;

        let checkpoint = match entry(state, "checkpoint")? {
            point if point.is_none() => None,
            point => {
                if lost.is_some() {
                    return Err(field("lost"));
                }
                let point = point.cast::<PyDict>()?;
                let at: usize = entry(point, "at")?.extract()?;
                if at < since || at >= held_end {
                    return Err(field("checkpoint.at"));
                }
                let cp_state_obj = entry(point, "state")?;
                let cp_state = (!cp_state_obj.is_none())
                    .then(|| StateWordsPlan::admit(cp_state_obj, node, "checkpoint.state", &name, budget))
                    .transpose()?;
                let raw = RawPlan::admit(
                    &entry(point, "raw")?,
                    node,
                    cp_state.is_some(),
                    &name,
                    at - since + 1,
                    data_dtypes,
                    budget,
                )?;
                Some(CheckpointPlan { at, state: cp_state, raw })
            }
        };

        Ok(ComputedPlan {
            name,
            valid_rows,
            since,
            first_present,
            state: carried,
            state_before_last,
            checkpoint,
            lost,
        })
    }

    pub(crate) fn materialize(self) -> PyResult<ComputedContinuation> {
        let state = self
            .state
            .map(|(at, words)| Ok::<_, PyErr>((at, words.materialize()?)))
            .transpose()?;
        let state_before_last = self
            .state_before_last
            .map(StateWordsPlan::materialize)
            .transpose()?;
        let checkpoint = self
            .checkpoint
            .map(|cp| {
                let state = cp.state.map(StateWordsPlan::materialize).transpose()?.map(StateWords::from);
                let raw = cp.raw.materialize()?;
                Ok::<_, PyErr>(Checkpoint { at: cp.at, state, raw })
            })
            .transpose()?;
        Ok(ComputedContinuation {
            name: self.name,
            valid_rows: self.valid_rows,
            since: self.since,
            first_present: self.first_present,
            state,
            state_before_last,
            checkpoint,
            lost: self.lost,
        })
    }
}
