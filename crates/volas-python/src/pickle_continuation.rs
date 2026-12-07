//! Two-phase (plan -> materialize) admission for pickled `DataFrame` continuations:
//! `origin`, `lead` rows, carried state words (`state`, `state_before_last`,
//! `checkpoint.state`) and `checkpoint.raw` columns. Every payload validates its
//! invariants and charges the shared [`PickleBudget`] before copying.

use std::collections::{HashMap, HashSet};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use volas_core::dataframe::StateBuffer;
use volas_core::{Checkpoint, Column, ComputedContinuation, DType, StateWords, VolasError};

use crate::pyerr;
use crate::pickle::{entry, malformed, ErrorKind};
use crate::pickle_admit::{materialize_plain, ColumnPlan, NumpyView, PickleBudget};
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

/// Admitted state-word array validated in place (regular slice or indexed non-regular
/// view) and deferred until Phase 2 materialization.
struct StateWordsPlan<'py> {
    array: Bound<'py, PyAny>,
    len: usize,
}

impl<'py> StateWordsPlan<'py> {
    /// Admit state words against `node` with zero payload copy for both regular and
    /// non-regular (strided, unaligned, byte-swapped) arrays.
    fn admit(
        array: Bound<'py, PyAny>,
        node: &volas_directive::Ast,
        field: &str,
        column: &str,
        holder_bytes: u128,
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let view = NumpyView::<f64>::inspect(&array)?
            .ok_or_else(|| malformed("the state words are not a 1-D float64 array"))?;
        let len = view.len();
        let bytes = len as u128 * 8 + holder_bytes;
        budget.check_additional(len, bytes, "NumPy values")?;
        let admitted = match view.as_slice() {
            Some(slice) => volas_directive::exec::admits_state(node, slice),
            None => volas_directive::exec::admits_state_by(node, len, |i| view.get(i)),
        };
        if !admitted {
            return Err(PyValueError::new_err(format!(
                "the frame's continuation is not its own: \"{field}\" of the cached column \"{column}\""
            )));
        }
        drop(view);
        budget.charge(len, bytes, "NumPy values")?;
        Ok(Self { array, len })
    }

    fn materialize(self) -> PyResult<Vec<f64>> {
        materialize_plain::<f64>(&self.array, self.len, "the state words", "float64")
    }
}

/// Admitted `computed.lost` error charged to [`PickleBudget`] in Phase 1 and copied
/// fallibly into Rust only in Phase 2.
struct LostPlan<'py> {
    kind: ErrorKind,
    message: Bound<'py, PyString>,
}

impl<'py> LostPlan<'py> {
    fn admit(raw: &Bound<'py, PyAny>, budget: &mut PickleBudget) -> PyResult<Option<Self>> {
        let Some((kind_py, message)) =
            raw.extract::<Option<(Bound<'py, PyString>, Bound<'py, PyString>)>>()?
        else {
            return Ok(None);
        };
        let kind = ErrorKind::parse(kind_py.to_str()?)?;
        let msg_bytes = crate::sequence::Utf8Counter::default().count(&message)? as u128;
        let bytes = std::mem::size_of::<VolasError>() as u128 + msg_bytes;
        budget.charge(1, bytes, "lost error")?;
        Ok(Some(Self { kind, message }))
    }

    fn materialize(self) -> PyResult<VolasError> {
        let text = self.message.to_str()?;
        let mut owned = String::new();
        volas_core::reserve_row_storage(text.len(), "lost error", |n| owned.try_reserve_exact(n))
            .map_err(crate::pyerr)?;
        owned.push_str(text);
        Ok(self.kind.into_error(owned))
    }
}

/// Admitted `checkpoint.raw` columns ready for Phase-2 materialization.
struct RawPlan<'py>(Vec<(String, ColumnPlan<'py>)>);

impl<'py> RawPlan<'py> {
    #[allow(clippy::too_many_arguments)]
    fn admit(
        state: &Bound<'py, PyAny>,
        node: &volas_directive::Ast,
        has_state: bool,
        raw_rows: usize,
        column: &str,
        max_rows: usize,
        history_dtypes: &mut HashMap<&str, DType>,
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let refuse = || {
            PyValueError::new_err(format!(
                "the frame's continuation is not its own: \"checkpoint.raw\" of the cached column \"{column}\""
            ))
        };
        let mut items = sequence_iter(state)?;
        if has_state {
            if raw_rows != 0 {
                return Err(refuse());
            }
            return match items.next() {
                None => Ok(RawPlan(Vec::new())),
                Some(item) => {
                    let _ = item?;
                    Err(refuse())
                }
            };
        }
        if raw_rows == 0 || raw_rows > max_rows {
            return Err(refuse());
        }
        let Some(mut expected) = volas_directive::exec::checkpoint_raw_columns(node) else {
            return Err(refuse());
        };
        // Pass A: admit the exact column-name set before unpacking any column tuple.
        let mut pairs = Vec::with_capacity(expected.len());
        for pair in items {
            let (name_py, col) = pair?.extract::<(Bound<'py, PyString>, Bound<'py, PyAny>)>()?;
            let name_str = name_py.to_str()?;
            if !expected.remove(name_str) || !history_dtypes.contains_key(name_str) {
                return Err(refuse());
            }
            pairs.push((name_str.to_owned(), col));
        }
        if !expected.is_empty() {
            return Err(refuse());
        }
        // Pass B: admit every column's declared length against the shared budget, then
        // check row bounds, height match with `raw_rows` and dtype compatibility against
        // the frame and lead before copying. A zero-column raw warm-up checkpoint carries
        // no column buffers, so charge its replay working set against the shared budget
        // directly; a backed one additionally checks its replay working set fits alongside
        // the admitted frame before materializing any raw buffer.
        if pairs.is_empty() {
            budget.charge(
                raw_rows,
                volas_directive::exec::DirectiveExecPlan::raw_replay_working_plan(node, raw_rows).peak_bytes(),
                "checkpoint raw rows",
            )?;
            return Ok(RawPlan(Vec::new()));
        }
        let mut planned = Vec::with_capacity(pairs.len());
        for (name, col_obj) in pairs {
            planned.push((name, ColumnPlan::inspect(&col_obj, budget)?));
        }
        for (name, plan) in &planned {
            let target_dtype = history_dtypes[name.as_str()];
            let Ok(joined) = Column::history_join_dtype(target_dtype, plan.dtype()) else {
                return Err(refuse());
            };
            if plan.len() != raw_rows {
                return Err(refuse());
            }
            *history_dtypes.get_mut(name.as_str()).expect("admitted data column") = joined;
        }
        budget.check_additional(
            raw_rows,
            volas_directive::exec::DirectiveExecPlan::raw_replay_working_plan(node, raw_rows).peak_bytes(),
            "checkpoint raw rows",
        )?;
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
        lead_rows: usize,
        history_dtypes: &mut HashMap<&str, DType>,
        computed_dtypes: &[DType],
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let mut items = sequence_iter(state)?;
        if lead_rows == 0 {
            return match items.next() {
                None => Ok(LeadPlan(Vec::new())),
                Some(pair) => {
                    let (name_py, _) = pair?.extract::<(Bound<'py, PyString>, Bound<'py, PyAny>)>()?;
                    let name_str = name_py.to_str()?;
                    Err(PyValueError::new_err(format!(
                        "the frame's continuation is not its own: rows of \"{name_str}\" before row 0"
                    )))
                }
            };
        }
        let mut seen = HashSet::with_capacity(history_dtypes.len());
        let mut planned = Vec::new();
        for pair in items {
            let (name_py, col_obj) = pair?.extract::<(Bound<'py, PyString>, Bound<'py, PyAny>)>()?;
            let name_str = name_py.to_str()?;
            if !history_dtypes.contains_key(name_str) || seen.contains(name_str) {
                return Err(PyValueError::new_err(format!(
                    "the frame's continuation is not its own: rows of \"{name_str}\" before row 0"
                )));
            }
            let name = name_str.to_owned();
            seen.insert(name.clone());
            planned.push((name, ColumnPlan::inspect(&col_obj, budget)?));
        }
        let unheld_bytes = volas_core::Continuation::unheld_lead_bytes(
            lead_rows,
            !history_dtypes.is_empty(),
            history_dtypes
                .iter()
                .filter(|&(name, _)| !seen.contains(*name))
                .map(|(_, &dt)| dt),
            computed_dtypes.iter().copied(),
        );
        if unheld_bytes > 0 {
            budget.charge(lead_rows, unheld_bytes, "lead rows")?;
        }
        volas_core::admit_rows(lead_rows).map_err(crate::pyerr)?;
        if lead_rows > origin {
            return Err(PyValueError::new_err(format!(
                "the frame's continuation is not its own: {lead_rows} rows before row 0, at position {origin}"
            )));
        }
        for (name, plan) in &planned {
            if plan.len() != lead_rows {
                return Err(PyValueError::new_err(format!(
                    "the frame's continuation is not its own: rows of \"{name}\" before row 0"
                )));
            }
            let target_dtype = history_dtypes[name.as_str()];
            match Column::history_join_dtype(plan.dtype(), target_dtype) {
                Ok(joined) => {
                    *history_dtypes.get_mut(name.as_str()).expect("admitted data column") = joined;
                }
                Err(error) => {
                    return Err(PyValueError::new_err(format!(
                        "the frame's continuation is not its own: \"lead\" rows of \"{name}\": {error}"
                    )));
                }
            }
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
    raw_rows: usize,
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
    lost: Option<LostPlan<'py>>,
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
        history_dtypes: &mut HashMap<&str, DType>,
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let refuse = |why: String| {
            PyValueError::new_err(format!("the frame's continuation is not its own: {why}"))
        };
        let field = |what: &str| refuse(format!("\"{what}\" of the cached column \"{name}\""));

        let valid_rows: usize = entry(state, "valid_rows")?.extract()?;
        let since: usize = entry(state, "since")?.extract()?;
        let first_present: Option<usize> = entry(state, "first_present")?.extract()?;
        let lost = LostPlan::admit(&entry(state, "lost")?, budget)?;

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

        let holder = StateBuffer::FROZEN_HEADER_BYTES as u128;
        let carried = carried_raw
            .map(|(at, arr)| Ok::<_, PyErr>((at, StateWordsPlan::admit(arr, node, "state", &name, holder, budget)?)))
            .transpose()?;
        let state_before_last = has_before
            .then(|| StateWordsPlan::admit(before_raw, node, "state_before_last", &name, holder, budget))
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
                    .then(|| StateWordsPlan::admit(cp_state_obj, node, "checkpoint.state", &name, StateWords::OWNED_HEADER_BYTES, budget))
                    .transpose()?;
                let raw_rows: usize = entry(point, "raw_rows")?.extract()?;
                let raw = RawPlan::admit(
                    &entry(point, "raw")?,
                    node,
                    cp_state.is_some(),
                    raw_rows,
                    &name,
                    at - since + 1,
                    history_dtypes,
                    budget,
                )?;
                Some(CheckpointPlan { at, state: cp_state, raw_rows, raw })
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
                let state = cp.state.map(StateWordsPlan::materialize).transpose()?
                    .map(StateWords::try_from).transpose().map_err(pyerr)?;
                let raw = cp.raw.materialize()?;
                Ok::<_, PyErr>(Checkpoint { at: cp.at, state, raw_rows: cp.raw_rows, raw })
            })
            .transpose()?;
        let lost = self.lost.map(LostPlan::materialize).transpose()?;
        Ok(ComputedContinuation {
            name: self.name,
            valid_rows: self.valid_rows,
            since: self.since,
            first_present: self.first_present,
            state,
            state_before_last,
            checkpoint,
            lost,
        })
    }
}
