//! The current wire records for source history, bound states and checkpoints.
//! Inspect their ranges and payloads under the shared budget before copying buffers.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyList, PyString, PyTuple};
use volas_compute::{Clock, IndicatorOptions, StateWords};
use volas_core::{Column, DType, ErrorKind, VolasError};
use volas_directive::exec::{validate_checkpoint_record, validate_state_record_by};
use volas_directive::live::{
    BoundStateWords, Carried, Checkpoint, CheckpointBinding, CheckpointPhase, ComputedContinuation,
    GenerationSpan, LiveContinuation, ObservationGeneration, SourceGeneration, SourceHistory, StageHistory, StateBuffer,
};
use volas_directive::Ast;

use crate::errors::pyerr;
use crate::numpy_array::from_vec;
use crate::pickle::{
    column_state, entry, error_state, malformed, named_columns, read_count, read_count_value, read_optional_count,
};
use crate::pickle_admit::{materialize_plain, ColumnPlan, NumpyView, PickleBudget};
use crate::sequence::sequence_iter;

fn read_clock(value: &Bound<'_, PyAny>) -> PyResult<Clock> {
    Clock::parse_state_name(value.extract::<&str>()?)
        .ok_or_else(|| malformed("unknown indicator clock"))
}

fn write_options(py: Python<'_>, options: IndicatorOptions) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("nan_policy", options.nan_policy.as_str())?;
    out.set_item("recursive_clock", options.recursive_clock.state_name())?;
    out.set_item("window_clock", options.window_clock.state_name())?;
    Ok(out)
}

pub(crate) fn read_options(value: &Bound<'_, PyAny>) -> PyResult<IndicatorOptions> {
    let value = value.cast_exact::<PyDict>()?;
    if value.len() != 3 {
        return Err(malformed("invalid indicator options record"));
    }
    Ok(IndicatorOptions {
        nan_policy: crate::reduction::nan_policy(entry(value, "nan_policy")?.extract::<&str>()?)?,
        recursive_clock: read_clock(&entry(value, "recursive_clock")?)?,
        window_clock: read_clock(&entry(value, "window_clock")?)?,
    })
}

fn read_source(value: &Bound<'_, PyAny>) -> PyResult<SourceGeneration> {
    let tuple = value.cast_exact::<PyTuple>()?;
    if tuple.len() != 3 {
        return Err(malformed("invalid source generation"));
    }
    let word = |i| -> PyResult<u64> {
        let int = tuple.get_item(i)?.cast_exact::<PyInt>()?.clone();
        int.extract::<u64>()
            .map_err(|_| malformed("invalid source generation"))
    };
    SourceGeneration::from_words([word(0)?, word(1)?, word(2)?]).map_err(pyerr)
}

pub(crate) fn write_source_history<'py>(
    py: Python<'py>,
    history: &SourceHistory,
) -> PyResult<Bound<'py, PyList>> {
    PyList::new(
        py,
        history.spans.iter().map(|span| {
            let [namespace_hi, namespace_lo, serial] = span.generation.words();
            (
                span.rows.start,
                span.rows.end,
                (namespace_hi, namespace_lo, serial),
            )
        }),
    )
}

pub(crate) fn read_source_history(
    value: &Bound<'_, PyAny>,
    retained: Range<usize>,
    budget: &mut PickleBudget,
) -> PyResult<SourceHistory> {
    let list = value.cast_exact::<PyList>()?;
    let count = list.len();
    budget.charge(
        count,
        count as u128 * size_of::<GenerationSpan>() as u128,
        "source history",
    )?;
    let mut spans = Vec::new();
    volas_core::reserve_row_storage(count, "source history", |n| spans.try_reserve_exact(n))
        .map_err(pyerr)?;
    // Indexed reads keep the count bounded even if an integer conversion changes the list.
    for i in 0..count {
        let item = list.get_item(i)?;
        let tuple = item.cast_exact::<PyTuple>()?;
        if tuple.len() != 3 {
            return Err(malformed("invalid source history entry"));
        }
        let start = read_count_value(&tuple.get_item(0)?, "source_history")?;
        let end = read_count_value(&tuple.get_item(1)?, "source_history")?;
        let source = tuple.get_item(2)?;
        spans.push(GenerationSpan {
            rows: start..end,
            generation: read_source(&source)?,
        });
    }
    if list.len() != count {
        return Err(malformed("source history mutated while unpickling"));
    }
    let history = SourceHistory { spans };
    history.validate(retained).map_err(pyerr)?;
    Ok(history)
}

fn write_binding<'py>(
    py: Python<'py>,
    binding: &CheckpointBinding,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let [namespace_hi, namespace_lo, serial] = binding.source.words();
    let phase = match binding.phase {
        CheckpointPhase::Closed => "closed",
        CheckpointPhase::Forming => "forming",
    };
    out.set_item("key", binding.key.as_ref())?;
    out.set_item("options", write_options(py, binding.options)?)?;
    out.set_item("source", (namespace_hi, namespace_lo, serial))?;
    out.set_item("history_start", binding.history_start)?;
    out.set_item("covered", (binding.covered.start, binding.covered.end))?;
    out.set_item("phase", phase)?;
    Ok(out)
}

fn read_binding(
    value: &Bound<'_, PyAny>,
    budget: &mut PickleBudget,
) -> PyResult<CheckpointBinding> {
    let value = value.cast_exact::<PyDict>()?;
    if value.len() != 6 {
        return Err(malformed("invalid checkpoint binding record"));
    }
    let key: Bound<'_, PyString> = entry(value, "key")?.extract()?;
    let bytes = crate::sequence::Utf8Counter::default().count(&key)?;
    budget.charge(
        1,
        bytes as u128 + size_of::<CheckpointBinding>() as u128,
        "checkpoint binding",
    )?;
    let covered = entry(value, "covered")?;
    let covered = covered.cast_exact::<PyTuple>()?;
    if covered.len() != 2 {
        return Err(malformed("invalid checkpoint binding covered"));
    }
    let start = read_count_value(&covered.get_item(0)?, "covered")?;
    let end = read_count_value(&covered.get_item(1)?, "covered")?;
    let phase = match entry(value, "phase")?.extract::<&str>()? {
        "closed" => CheckpointPhase::Closed,
        "forming" => CheckpointPhase::Forming,
        _ => return Err(malformed("invalid checkpoint phase")),
    };
    Ok(CheckpointBinding {
        key: Arc::from(key.to_str()?),
        options: read_options(&entry(value, "options")?)?,
        source: read_source(&entry(value, "source")?)?,
        history_start: read_count(value, "history_start")?,
        covered: start..end,
        phase,
    })
}

fn write_endpoint(py: Python<'_>, state: BoundStateWords) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("binding", write_binding(py, &state.binding)?)?;
    out.set_item("words", from_vec(py, state.words)?)?;
    Ok(out)
}

pub(crate) fn write_computed<'py>(
    py: Python<'py>,
    column: ComputedContinuation,
    checkpoint_words: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("name", &column.name)?;
    out.set_item("binding_key", column.binding_key.as_ref())?;
    out.set_item("options", write_options(py, column.options)?)?;
    out.set_item("valid_rows", column.valid_rows)?;
    out.set_item("since", column.since)?;
    out.set_item("first_present", column.first_present)?;
    out.set_item(
        "state",
        column
            .state
            .map(|state| write_endpoint(py, state))
            .transpose()?,
    )?;
    out.set_item(
        "state_before_last",
        column
            .state_before_last
            .map(|state| write_endpoint(py, state))
            .transpose()?,
    )?;
    let checkpoint = column
        .checkpoint
        .map(|point| {
            let record = PyDict::new(py);
            record.set_item("binding", write_binding(py, point.binding())?)?;
            if let Some(words) = checkpoint_words {
                record.set_item("kind", "state")?;
                record.set_item("state", from_vec(py, words)?)?;
            } else {
                record.set_item("kind", "raw")?;
                record.set_item("columns", named_columns(py, &point.raw)?)?;
                if let Some(positions) = point.observation_positions() {
                    record.set_item("positions", PyList::new(py, positions.iter().copied())?)?;
                    record.set_item("generations", PyList::new(py, point.observation_generations().iter().map(|run| {
                        let [hi, lo, serial] = run.token.words();
                        (run.end, (hi, lo, serial))
                    }))?)?;
                }
                if !point.stage_history().is_empty() {
                    let stages = point.stage_history().iter().map(|stage| {
                        Ok((PyList::new(py, stage.positions().iter().copied())?, column_state(py, stage.input())?))
                    }).collect::<PyResult<Vec<_>>>()?;
                    record.set_item("stages", stages)?;
                }
            }
            Ok::<_, PyErr>(record)
        })
        .transpose()?;
    out.set_item("checkpoint", checkpoint)?;
    out.set_item("lost", column.lost.as_ref().map(error_state).transpose()?)?;
    Ok(out)
}

/// Check that `(origin, height)` fits absolute row addressing and, when the frame
/// carries cached directives, the float64-exact row limit (`2^53`).
pub(crate) fn admit_origin_range(origin: usize, height: usize, carried: bool) -> PyResult<usize> {
    LiveContinuation::admit_origin_range(origin, height, carried).map_err(pyerr)
}

pub(crate) fn admit_retained_start(origin: usize, lead_rows: usize) -> PyResult<usize> {
    LiveContinuation::admit_retained_start(origin, lead_rows).map_err(pyerr)
}

/// Indexed preflight over the original array, with copying deferred to materialization.
struct StateWordsPlan<'py> {
    binding: CheckpointBinding,
    array: Bound<'py, PyAny>,
    len: usize,
}

impl<'py> StateWordsPlan<'py> {
    /// Admit state words against `node` with zero payload copy for both regular and
    /// non-regular (strided, unaligned, byte-swapped) arrays.
    fn admit(
        array: Bound<'py, PyAny>,
        binding: CheckpointBinding,
        node: &Ast,
        (key, options, since): (&str, IndicatorOptions, usize),
        (column, field): (&str, &str),
        holder_bytes: u128,
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let invalid = |reason: &str| {
            pyerr(LiveContinuation::refuse(format!(
                "{field:?} of the cached column {column:?}: {reason}"
            )))
        };
        let view = NumpyView::<f64>::inspect(&array)?
            .ok_or_else(|| invalid("the state words are not a 1-D float64 array"))?;
        let len = view.len();
        let bytes = len as u128 * 8 + holder_bytes;
        budget.charge(len, bytes, "NumPy values")?;
        validate_state_record_by(node, key, options, since, &binding, len, |i| view.get(i))
            .map_err(|err| match err {
                VolasError::Value(reason) => invalid(&reason),
                other => pyerr(other),
            })?;
        drop(view);
        Ok(Self {
            binding,
            array,
            len,
        })
    }

    fn materialize(self) -> PyResult<BoundStateWords> {
        let words = materialize_plain::<f64>(&self.array, self.len, "the state words", "float64")?;
        Ok(BoundStateWords {
            binding: self.binding,
            words,
        })
    }
}

/// Admitted `computed.lost` error charged to [`PickleBudget`] in Phase 1 and copied
/// fallibly into Rust only in Phase 2.
pub(crate) struct LostPlan<'py> {
    kind: ErrorKind,
    message: Bound<'py, PyString>,
}

impl<'py> LostPlan<'py> {
    pub(crate) fn admit(raw: &Bound<'py, PyAny>, budget: &mut PickleBudget) -> PyResult<Option<Self>> {
        let Some((kind_py, message)) =
            raw.extract::<Option<(Bound<'py, PyString>, Bound<'py, PyString>)>>()?
        else {
            return Ok(None);
        };
        let kind_str = kind_py.to_str()?;
        let kind = ErrorKind::parse(kind_str)
            .ok_or_else(|| malformed(&format!("error kind {kind_str:?}")))?;
        let msg_bytes = crate::sequence::Utf8Counter::default().count(&message)? as u128;
        let bytes = std::mem::size_of::<VolasError>() as u128 + msg_bytes;
        budget.charge(1, bytes, "lost error")?;
        Ok(Some(Self { kind, message }))
    }

    pub(crate) fn materialize(self) -> PyResult<VolasError> {
        let text = self.message.to_str()?;
        let mut owned = String::new();
        volas_core::reserve_row_storage(text.len(), "lost error", |n| owned.try_reserve_exact(n))
            .map_err(pyerr)?;
        owned.push_str(text);
        Ok(self.kind.into_error(owned))
    }
}

/// Admitted `checkpoint.raw` columns ready for Phase-2 materialization.
struct RawPlan<'py>(Vec<(String, ColumnPlan<'py>)>);

impl<'py> RawPlan<'py> {
    #[expect(clippy::too_many_arguments, reason = "raw checkpoint preflight needs schema, extent, clock and budget")]
    fn admit(
        state: &Bound<'py, PyAny>,
        node: &Ast,
        options: IndicatorOptions,
        raw_rows: usize,
        packed: bool,
        column: &str,
        history_dtypes: &HashMap<&str, DType>,
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let refuse = || {
            pyerr(LiveContinuation::refuse(format!(
                "\"checkpoint.raw\" of the cached column \"{column}\""
            )))
        };
        let items = state.cast_exact::<PyList>()?;
        let Some(mut expected) = volas_directive::exec::checkpoint_raw_columns(node, options) else {
            return Err(refuse());
        };
        if items.len() != expected.len() {
            return Err(refuse());
        }
        // Pass A: admit the exact column-name set before unpacking any column tuple.
        let mut pairs = Vec::with_capacity(expected.len());
        for pair in items.iter() {
            let (name_py, col): (Bound<'py, PyString>, Bound<'py, PyAny>) =
                pair.cast_exact::<PyTuple>()?.extract()?;
            let name_str = name_py.to_str()?;
            if !expected.remove(name_str) || !history_dtypes.contains_key(name_str) {
                return Err(refuse());
            }
            budget.admit_live(|budget| budget.charge(
                1,
                size_of::<(String, Column)>() as u128 + name_str.len() as u128,
                "raw checkpoint columns",
            ))?;
            pairs.push((name_str.to_owned(), col));
        }
        if !expected.is_empty() {
            return Err(refuse());
        }
        // Pass B: admit every column's declared length against the shared budget, then
        // check its height and exact source dtype before copying. A zero-column checkpoint
        // carries no buffers, so charge its replay working set against the shared budget
        // directly. A backed checkpoint reserves room beside all restored buffers.
        if pairs.is_empty() {
            if packed {
                return Ok(RawPlan(Vec::new()));
            }
            budget.charge(
                raw_rows,
                volas_directive::exec::DirectiveExecPlan::raw_replay_working_plan(node, raw_rows)
                    .peak_bytes(),
                "checkpoint raw rows",
            )?;
            return Ok(RawPlan(Vec::new()));
        }
        let mut planned = Vec::with_capacity(pairs.len());
        for (name, col_obj) in pairs {
            let plan = budget.admit_live(|budget| ColumnPlan::inspect(&col_obj, budget))?;
            planned.push((name, plan));
        }
        for (name, plan) in &planned {
            if plan.len() != raw_rows
                || Column::history_join_dtype(plan.dtype(), history_dtypes[name.as_str()]).is_err()
            {
                return Err(refuse());
            }
        }
        if !packed {
            budget.require_workspace(
                raw_rows,
                volas_directive::exec::DirectiveExecPlan::raw_replay_working_plan(node, raw_rows)
                    .peak_bytes(),
                "checkpoint raw rows",
            )?;
        }
        Ok(RawPlan(planned))
    }

    fn materialize(self) -> PyResult<Vec<(String, Column)>> {
        self.0
            .into_iter()
            .map(|(name, col)| Ok((name, col.materialize()?)))
            .collect()
    }
}

/// Admitted `lead` `(name, column)` pairs ready for Phase-2 materialization.
pub(crate) struct LeadPlan<'py>(Vec<(String, ColumnPlan<'py>)>);

impl<'py> LeadPlan<'py> {
    pub(crate) fn admit(
        state: &Bound<'py, PyAny>,
        lead_rows: usize,
        history_dtypes: &HashMap<&str, DType>,
        computed_dtypes: &[DType],
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let mut items = sequence_iter(state)?;
        if lead_rows == 0 {
            return match items.next() {
                None => Ok(LeadPlan(Vec::new())),
                Some(pair) => {
                    let (name_py, _) =
                        pair?.extract::<(Bound<'py, PyString>, Bound<'py, PyAny>)>()?;
                    let name_str = name_py.to_str()?;
                    Err(pyerr(LiveContinuation::refuse(format!(
                        "rows of \"{name_str}\" before row 0"
                    ))))
                }
            };
        }
        let mut seen = HashSet::with_capacity(history_dtypes.len());
        let mut planned = Vec::new();
        for pair in items {
            let (name_py, col_obj) =
                pair?.extract::<(Bound<'py, PyString>, Bound<'py, PyAny>)>()?;
            let name_str = name_py.to_str()?;
            if !history_dtypes.contains_key(name_str) || seen.contains(name_str) {
                return Err(pyerr(LiveContinuation::refuse(format!(
                    "rows of \"{name_str}\" before row 0"
                ))));
            }
            let name = name_str.to_owned();
            seen.insert(name.clone());
            let plan = budget.admit_live(|budget| ColumnPlan::inspect(&col_obj, budget))?;
            planned.push((name, plan));
        }
        let unheld_bytes = LiveContinuation::unheld_lead_bytes(
            lead_rows,
            !history_dtypes.is_empty(),
            history_dtypes
                .iter()
                .filter(|&(name, _)| !seen.contains(*name))
                .map(|(_, &dt)| dt),
            computed_dtypes.iter().copied(),
        );
        if unheld_bytes > 0 {
            budget.require_workspace(lead_rows, unheld_bytes, "lead rows")?;
        }
        volas_core::admit_rows(lead_rows).map_err(pyerr)?;
        for (name, plan) in &planned {
            if plan.len() != lead_rows {
                return Err(pyerr(LiveContinuation::refuse(format!(
                    "rows of \"{name}\" before row 0"
                ))));
            }
            let target_dtype = history_dtypes[name.as_str()];
            if let Err(error) = Column::history_join_dtype(plan.dtype(), target_dtype) {
                return Err(pyerr(LiveContinuation::refuse_lead_error(name, &error)));
            }
        }
        Ok(LeadPlan(planned))
    }

    pub(crate) fn materialize(self) -> PyResult<Vec<(String, Column)>> {
        self.0
            .into_iter()
            .map(|(name, col)| Ok((name, col.materialize()?)))
            .collect()
    }
}

enum StagePlan<'py> {
    Input(Vec<usize>, ColumnPlan<'py>),
    State(ColumnPlan<'py>),
}

impl StagePlan<'_> {
    fn positions(&self) -> &[usize] {
        match self {
            Self::Input(positions, _) => positions,
            Self::State(_) => &[],
        }
    }

    fn materialize(self) -> PyResult<StageHistory> {
        Ok(match self {
            Self::Input(positions, plan) => StageHistory::Input { positions, column: plan.materialize()? },
            Self::State(plan) => StageHistory::State(plan.materialize()?),
        })
    }
}

fn admit_positions(
    value: &Bound<'_, PyAny>, budget: &mut PickleBudget,
    limit: usize, extent: Range<usize>,
) -> PyResult<Vec<usize>> {
    let list = value.cast_exact::<PyList>()?;
    let count = list.len();
    let invalid = || malformed("invalid checkpoint observation coordinates");
    if count > limit {
        return Err(invalid());
    }
    budget.admit_live(|budget| budget.charge(
        count, count as u128 * size_of::<usize>() as u128, "checkpoint observation positions",
    ))?;
    let mut positions = volas_core::reserve_rows(count, "checkpoint observation positions").map_err(pyerr)?;
    for position in list.iter() {
        let row = read_count_value(&position, "checkpoint observation position")?;
        if !extent.contains(&row) || positions.last().is_some_and(|&last| row <= last) {
            return Err(invalid());
        }
        positions.push(row);
    }
    Ok(positions)
}

fn admit_stages<'py>(
    value: &Bound<'py, PyAny>,
    node: &Ast,
    binding: &CheckpointBinding,
    budget: &mut PickleBudget,
) -> PyResult<Vec<StagePlan<'py>>> {
    use volas_directive::CheckpointStageLayout;

    let items = value.cast_exact::<PyList>()?;
    let invalid = || malformed("invalid checkpoint window stages");
    let covered = binding.covered.len();
    let mut count = 0usize;
    volas_directive::exec::checkpoint_stage_lookbacks(node, binding.options, covered, |_| {
        count += 1;
        Ok::<_, PyErr>(())
    })?;
    if count == 0 || count != items.len() {
        return Err(invalid());
    }
    budget.admit_live(|budget| budget.charge(
        count, count as u128 * size_of::<StageHistory>() as u128, "checkpoint window stages",
    ))?;
    budget.charge(count, count as u128 * size_of::<StagePlan<'_>>() as u128, "checkpoint stage decoding")?;
    let mut stages = volas_core::reserve_rows(count, "checkpoint stage decoding").map_err(pyerr)?;
    volas_directive::exec::checkpoint_stage_lookbacks(node, binding.options, covered, |layout| {
        let item = items.get_item(stages.len())?;
        let (positions, input): (Bound<'py, PyAny>, Bound<'py, PyAny>) =
            item.cast_exact::<PyTuple>()?.extract()?;
        let limit = match &layout {
            CheckpointStageLayout::Window(limit) => *limit,
            CheckpointStageLayout::State(_) | CheckpointStageLayout::Covered(_) => 0,
        };
        let positions = admit_positions(&positions, budget, limit, binding.covered.clone())?;
        let plan = budget.admit_live(|budget| ColumnPlan::inspect(&input, budget))?;
        let raw = matches!(&layout, CheckpointStageLayout::Window(_));
        let valid = match layout {
            CheckpointStageLayout::Window(_) => plan.len() == positions.len(),
            CheckpointStageLayout::State(width) => {
                width > 0 && positions.is_empty() && plan.dtype() == volas_core::DType::F64
                    && plan.len() == width
            }
            CheckpointStageLayout::Covered(layout) => plan.inspect_f64_words(|view| {
                layout.accepts(binding.covered.clone(), view.len(), |i| view.get(i))
            })?,
        };
        if !valid { return Err(invalid()); }
        stages.push(if raw { StagePlan::Input(positions, plan) } else { StagePlan::State(plan) });
        Ok::<_, PyErr>(())
    })?;
    Ok(stages)
}

enum CheckpointPlan<'py> {
    State {
        plan: StateWordsPlan<'py>,
    },
    Raw {
        binding: CheckpointBinding,
        columns: RawPlan<'py>,
        positions: Option<Vec<usize>>,
        stages: Vec<StagePlan<'py>>,
        generations: Vec<ObservationGeneration>,
    },
}

impl CheckpointPlan<'_> {
    fn materialize(self, budget: &mut PickleBudget) -> PyResult<Checkpoint> {
        match self {
            Self::State { plan } => {
                let BoundStateWords { binding, words } = plan.materialize()?;
                let count = words.len();
                let bytes = StateWords::COLD_HEADER_BYTES + words.capacity() as u128 * 8;
                let words = budget.materialize_live_words(count, bytes, |budget| {
                    StateWords::from_vec_in(words, budget).map_err(pyerr)
                })?;
                budget.materialize(|budget| Checkpoint::with_state_in(binding, words, budget).map_err(pyerr))
            }
            Self::Raw { binding, columns, positions, stages, generations } => budget.materialize(|budget| {
                let columns = columns.materialize()?;
                match positions {
                    Some(positions) => {
                        let mut inputs = volas_core::reserve_rows(stages.len(), "checkpoint window stages").map_err(pyerr)?;
                        for stage in stages {
                            inputs.push(stage.materialize()?);
                        }
                        Checkpoint::with_window_history_in(binding, columns, positions, inputs, generations, budget)
                    }
                    None => Checkpoint::with_raw_in(binding, columns, budget),
                }.map_err(pyerr)
            }),
        }
    }
}

/// An admitted cached directive column's continuation, ready to materialize.
pub(crate) struct ComputedPlan<'py> {
    name: String,
    binding_key: Arc<str>,
    options: IndicatorOptions,
    valid_rows: usize,
    since: usize,
    first_present: Option<usize>,
    state: Option<StateWordsPlan<'py>>,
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
        key: &str,
        stale_by_write: bool,
        options: IndicatorOptions,
        height: usize,
        origin: usize,
        held_end: usize,
        source_history: &SourceHistory,
        history_dtypes: &HashMap<&str, DType>,
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let refuse = |why: String| pyerr(LiveContinuation::refuse(why));
        let field = |what: &str| refuse(format!("\"{what}\" of the cached column \"{name}\""));

        if state.len() != 10 {
            return Err(malformed("invalid computed column record"));
        }
        let saved_key = entry(state, "binding_key")?;
        let saved_key = saved_key.cast_exact::<PyString>()?;
        let saved_len = crate::sequence::Utf8Counter::default().count(saved_key)?;
        if !stale_by_write {
            if saved_len != key.len() || saved_key.to_str()? != key {
                return Err(field("binding_key"));
            }
        } else if saved_len == 0 {
            return Err(field("binding_key"));
        }
        budget.charge(
            1,
            size_of::<Arc<str>>() as u128 + saved_len as u128,
            "computed binding key",
        )?;
        let effective_key = if stale_by_write {
            saved_key.to_str()?
        } else {
            key
        };
        let valid_rows = read_count(state, "valid_rows")?;
        let since = read_count(state, "since")?;
        let first_present = read_optional_count(state, "first_present")?;
        let lost = LostPlan::admit(&entry(state, "lost")?, budget)?;

        if valid_rows > height || since > origin {
            return Err(refuse(format!("the cached column \"{name}\"")));
        }
        let end = origin + valid_rows;

        if first_present.is_some_and(|at| at >= held_end) {
            return Err(field("first_present"));
        }

        let admit_binding = |value: &Bound<'_, PyAny>,
                             field_name: &str,
                             stateful: bool,
                             checkpoint: bool,
                             budget: &mut PickleBudget| {
            let binding = read_binding(value, budget)?;
            let key_matches = binding.key.as_ref() == effective_key
                || (checkpoint
                    && stale_by_write
                    && volas_directive::exec::same_binding_lineage(effective_key, &binding.key));
            let expected_phase = if height > 0 && binding.covered.end == held_end {
                CheckpointPhase::Forming
            } else {
                CheckpointPhase::Closed
            };
            if !key_matches
                || binding.options != options
                || !volas_directive::exec::checkpoint_history_start_is_valid(
                    node, stateful, binding.history_start, since,
                )
                || binding.covered.start != binding.history_start
                || binding.covered.is_empty()
                || binding.covered.end > held_end
                || binding.phase != expected_phase
                || !source_history.proves(&binding)
            {
                return Err(field(field_name));
            }
            Ok(binding)
        };
        let endpoint =
            |field_name: &str, expected_end: Option<usize>, header: u128, budget: &mut PickleBudget| {
                let record = entry(state, field_name)?;
                if record.is_none() {
                    return Ok(None);
                }
                let record = record.cast_exact::<PyDict>()?;
                if record.len() != 2 {
                    return Err(field(field_name));
                }
                let binding = admit_binding(&entry(record, "binding")?, field_name, true, false, budget)?;
                if expected_end != Some(binding.covered.end) {
                    return Err(field(field_name));
                }
                let plan = budget.admit_live(|budget| {
                    StateWordsPlan::admit(
                        entry(record, "words")?,
                        binding,
                        node,
                        (effective_key, options, since),
                        (&name, field_name),
                        header,
                        budget,
                    )
                })?;
                Ok(Some(plan))
            };
        let carried = endpoint("state", (valid_rows > 0).then_some(end), StateBuffer::FROZEN_HEADER_BYTES as u128, budget)?;
        let previous_end = (carried.is_some() && valid_rows > 1).then(|| end - 1);
        let state_before_last = endpoint("state_before_last", previous_end, 0, budget)?;

        let checkpoint = match entry(state, "checkpoint")? {
            point if point.is_none() => None,
            point => {
                if lost.is_some() {
                    return Err(field("lost"));
                }
                let point = point.cast_exact::<PyDict>()?;
                let kind = entry(point, "kind")?;
                let kind = kind.extract::<&str>()?;
                let packed = kind == "raw" && point.contains("positions")?;
                let staged = packed && point.contains("stages")?;
                let fields = 3 + 2 * usize::from(packed) + usize::from(staged);
                if point.len() != fields {
                    return Err(field("checkpoint"));
                }
                let binding = admit_binding(
                    &entry(point, "binding")?, "checkpoint.binding", kind != "raw", true, budget,
                )?;
                Some(match kind {
                    "state" => {
                        let checkpoint_key = Arc::clone(&binding.key);
                        let plan = budget.admit_live(|budget| {
                            StateWordsPlan::admit(
                                entry(point, "state")?,
                                binding,
                                node,
                                (checkpoint_key.as_ref(), options, since),
                                (&name, "checkpoint.state"),
                                StateWords::COLD_HEADER_BYTES,
                                budget,
                            )
                        })?;
                        CheckpointPlan::State { plan }
                    }
                    "raw" => {
                        let positions = if packed {
                            Some(admit_positions(
                                &entry(point, "positions")?, budget,
                                volas_directive::exec::checkpoint_raw_row_limit(node, binding.options, true), binding.covered.clone(),
                            )?)
                        } else {
                            None
                        };
                        let rows = positions.as_ref().map_or(binding.covered.len(), Vec::len);
                        if !volas_directive::raw_checkpoint_extent_is_valid(node, binding.options, rows, packed) {
                            return Err(field("checkpoint.raw"));
                        }
                        let stages = if staged {
                            admit_stages(&entry(point, "stages")?, node, &binding, budget)?
                        } else {
                            Vec::new()
                        };
                        let generations = if let Some(positions) = &positions {
                            let items = entry(point, "generations")?;
                            let items = items.cast_exact::<PyList>()?;
                            let coordinates = Checkpoint::observation_coordinates(positions, stages.iter().map(StagePlan::positions));
                            let count = items.len();
                            if count == 0 || count > coordinates.clone().count() {
                                return Err(field("checkpoint.generations"));
                            }
                            budget.admit_live(|budget| budget.charge(
                                count, count as u128 * size_of::<ObservationGeneration>() as u128,
                                "checkpoint observation generations",
                            ))?;
                            let mut generations = volas_core::reserve_rows(count, "checkpoint observation generations").map_err(pyerr)?;
                            for i in 0..count {
                                let run = items.get_item(i)?;
                                let run = run.cast_exact::<PyTuple>()?;
                                if run.len() != 2 {
                                    return Err(field("checkpoint.generations"));
                                }
                                let end = read_count_value(&run.get_item(0)?, "checkpoint generation end")?;
                                let token = read_source(&run.get_item(1)?)?;
                                generations.push(ObservationGeneration { end, token });
                            }
                            if !ObservationGeneration::matches(&generations, coordinates, |row| {
                                source_history.generation_at(row)
                            }) {
                                return Err(field("checkpoint.generations"));
                            }
                            generations
                        } else {
                            Vec::new()
                        };
                        let columns = RawPlan::admit(
                            &entry(point, "columns")?,
                            node,
                            binding.options,
                            rows,
                            packed,
                            &name,
                            history_dtypes,
                            budget,
                        )?;
                        CheckpointPlan::Raw { binding, columns, positions, stages, generations }
                    }
                    _ => return Err(field("checkpoint")),
                })
            }
        };

        Ok(ComputedPlan {
            name,
            binding_key: Arc::from(effective_key),
            options,
            valid_rows,
            since,
            first_present,
            state: carried,
            state_before_last,
            checkpoint,
            lost,
        })
    }

    pub(crate) fn materialize(self, budget: &mut PickleBudget) -> PyResult<ComputedContinuation> {
        let state = self.state.map(StateWordsPlan::materialize).transpose()?;
        let state_before_last = self
            .state_before_last
            .map(StateWordsPlan::materialize)
            .transpose()?;
        let checkpoint = self
            .checkpoint
            .map(|checkpoint| checkpoint.materialize(budget))
            .transpose()?;
        let lost = self.lost.map(LostPlan::materialize).transpose()?;
        Ok(ComputedContinuation {
            name: self.name,
            binding_key: self.binding_key,
            options: self.options,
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

/// Recheck the owned buffers in case a Python object changed a borrowed array
/// after preflight. Both checks use the directive layer's current codec.
pub(crate) fn admits_carried(node: &Ast, carried: Carried<'_>) -> bool {
    match carried {
        Carried::State { binding, words } => validate_state_record_by(
            node,
            &binding.key,
            binding.options,
            binding.history_start,
            binding,
            words.len(),
            |i| words[i],
        )
        .is_ok(),
        Carried::Checkpoint(point) => {
            let binding = point.binding();
            validate_checkpoint_record(
                node,
                &binding.key,
                binding.options,
                binding.history_start,
                point,
            )
            .is_ok()
        }
    }
}
