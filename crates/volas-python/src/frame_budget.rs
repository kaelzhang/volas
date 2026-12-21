//! The frame's budget: the one owner of the bytes building a frame from its planned
//! inputs holds at once — while its plans are read, when the frame is admitted, as each
//! column and the index are built, and as a cast (a `dtype=` cast, a `to_datetime`
//! ingestion: one [`CastTarget`]) rewrites the columns built.

use pyo3::{prelude::*, types::PyString};
use volas_core::column::CastPlan;
use volas_core::materialization::{AllocLayout, AllocPlan, ExternalLayout, VecLayout};
use volas_core::{CastTarget, Column, DType, FloatNaNMode, MemoryBudget, MemoryReservation};

use crate::frame_input::{
    check_column_dtype, check_index_dtype, declared, ColumnBudget, ColumnPlan, Inspected, PyColumnPlan,
};
use crate::pyerr;

/// What a refusal of the frame's bytes calls them.
const STORAGE: &str = "frame input bytes";

/// The frame's budget — the one owner of its peak, the most bytes building it holds at
/// once — and of what its plans may hold. Building a column holds what the columns built
/// before it retain, its own peak, and what every input after it already holds
/// ([`ColumnBudget::held`]: the list a sequence was read into lives from its planning to
/// its build); building the index (after the columns) holds what every column retains
/// and its own peak; casting the columns built holds what every column and the index
/// retain beside what the cast makes.
pub(crate) struct FrameBudget<'a> {
    columns: Vec<ColumnBudget>,
    index: Option<ColumnBudget>,
    cast: Option<CastTarget<'a>>,
}

/// Reserve `bytes` on `budget` for an external allocation and return the live guard.
pub(crate) fn reserve_in_budget(
    budget: &mut MemoryBudget,
    count: usize,
    bytes: u128,
    role: &'static str,
) -> PyResult<MemoryReservation> {
    let mut scope = budget.scope();
    let guard = {
        let mut sink = scope.sink(role);
        sink.reserve(count, bytes).map_err(pyerr)?
    };
    scope.commit();
    Ok(guard)
}

/// Run `f` with an `AllocSink` attached to the same ledger as `budget`.
pub(crate) fn with_shared_sink<R>(
    budget: &MemoryBudget,
    role: &'static str,
    f: impl FnOnce(&mut volas_core::AllocSink<'_, '_>) -> PyResult<R>,
) -> PyResult<R> {
    let mut sub = budget.ledger().open_budget();
    let mut scope = sub.scope();
    let out = {
        let mut sink = scope.sink(role);
        f(&mut sink)?
    };
    scope.commit();
    Ok(out)
}

/// Reserve `bytes` on `budget`'s ledger and return the live guard.
pub(crate) fn reserve_shared(
    budget: &MemoryBudget,
    count: usize,
    bytes: u128,
    role: &'static str,
) -> PyResult<MemoryReservation> {
    with_shared_sink(budget, role, |sink| sink.reserve(count, bytes).map_err(pyerr))
}

/// The frame's peak envelope as a pending sequence plan holds `h` bytes: `max(with + h, without)` —
/// callers reserve and hold the returned [`MemoryReservation`] across each allocation step.
#[derive(Clone, Copy)]
pub(crate) struct PeakEnvelope {
    before: u128,
    building: u128,
    after: u128,
    /// The frame's most rows (the count a refusal names).
    rows: usize,
}

impl PeakEnvelope {
    /// Reserve the peak before, during, or after building the column from its held cells,
    /// returning a live guard that stays held across the allocation.
    pub(crate) fn reserve(
        self, held: u128, payload: u128, budget: &MemoryBudget, role: &'static str,
    ) -> PyResult<MemoryReservation> {
        let bytes = self.before.saturating_add(held)
            .max(self.building.saturating_add(held).saturating_add(payload))
            .max(self.after.saturating_add(payload));
        reserve_shared(budget, self.rows, bytes, role)
    }
}

impl<'a> FrameBudget<'a> {
    /// The budget of the frame of `columns` and `index`, its columns cast by `cast`
    /// once built (none: kept as built).
    fn new(
        columns: Vec<ColumnBudget>,
        index: Option<ColumnBudget>,
        cast: Option<CastTarget<'a>>,
    ) -> Self {
        Self { columns, index, cast }
    }

    /// The bytes building each column holds, then the index's.
    fn terms(&self) -> (Vec<u128>, u128) {
        let index_held = self.index.map_or(0, |index| index.held);
        let mut later = self.columns.iter().fold(index_held, |held, b| held.saturating_add(b.held));
        let mut built = 0u128;
        let mut terms = Vec::with_capacity(self.columns.len());
        for b in &self.columns {
            later = later.saturating_sub(b.held);
            terms.push(built.saturating_add(b.peak).saturating_add(later));
            built = built.saturating_add(b.retained);
        }
        (terms, self.index.map_or(0, |index| built.saturating_add(index.index_peak())))
    }

    /// The most bytes casting the columns built holds: what the columns and the index
    /// retain, plus what the cast makes of every column.
    fn cast_peak(&self) -> PyResult<u128> {
        let Some(target) = self.cast else { return Ok(0) };
        let persistent = self.retained().saturating_add(self.index.map_or(0, ColumnBudget::index_retained));
        let mut cast_bytes = 0u128;
        for b in &self.columns {
            let est = planned_cast_bytes(target, b)?;
            cast_bytes = cast_bytes.saturating_add(est);
        }
        if cast_bytes == 0 {
            return Ok(persistent);
        }
        let count = self.columns.len() + usize::from(self.index.is_some());
        let directory = VecLayout::<(Column, MemoryReservation)>::new(count)
            .exact_bytes()
            .map_err(pyerr)?;
        Ok(persistent.saturating_add(cast_bytes).saturating_add(directory))
    }

    /// The frame's peak.
    fn peak(&self) -> PyResult<u128> {
        let (terms, index) = self.terms();
        Ok(terms.into_iter().fold(index.max(self.cast_peak()?), u128::max))
    }

    /// The bytes the columns retain once built.
    fn retained(&self) -> u128 {
        self.columns.iter().fold(0, |bytes, b| bytes.saturating_add(b.retained))
    }

    /// The most rows of an input (the count a refusal names).
    fn rows(&self) -> usize {
        self.columns.iter().chain(&self.index).map(|b| b.rows).max().unwrap_or(0)
    }

    /// Plan the frame of the columns `values` and the index `index`, its columns to be
    /// cast by `cast` once built. What every input declares is inspected first, before
    /// any value or extent of any input is read, and the refusals it decides come
    /// first: an index dtype that labels no row, an input of no volas dtype, a column
    /// dtype `cast` does not take ([`preflight`]). Then every input is priced; then each
    /// sequence (no list, tuple, array or pandas object) is read into the list its plan
    /// holds, refused — before it holds past them — once the frame's peak with what it
    /// holds exceeds the host's physical memory (a `MemoryError`, as the frame's own
    /// admission refuses it). The exact text a cast to `str` writes is read from values
    /// a plan reads in place.
    pub(crate) fn plan_in<'py>(
        values: &[Bound<'py, PyAny>],
        index: Option<&Bound<'py, PyAny>>,
        cast: Option<CastTarget<'a>>,
        names: &[String],
        mode: Option<FloatNaNMode>,
        budget: &mut MemoryBudget,
    ) -> PyResult<(Vec<PyColumnPlan<'py>>, Option<PyColumnPlan<'py>>)> {
        preflight(values, index, cast, names)?;
        let mut inspected = Vec::with_capacity(values.len());
        let mut plan_holds: Vec<MemoryReservation> = Vec::with_capacity(values.len());
        for value in values {
            let input = Inspected::inspect(value, mode, budget)?;
            let price = match &input {
                Inspected::Planned(plan) => admit_single_in(plan.as_ref(), budget, STORAGE)?,
                Inspected::Pending(..) => {
                    let price = input.budget();
                    let _peak = reserve_in_budget(budget, price.rows, price.peak, STORAGE)?;
                    price
                }
            };
            let delta = price
                .retained
                .saturating_add(if matches!(input, Inspected::Planned(_)) {
                    price.held
                } else {
                    0
                });
            if delta > 0 {
                plan_holds.push(reserve_in_budget(budget, price.rows, delta, STORAGE)?);
            }
            inspected.push(input);
        }
        let index = index.map(|value| Inspected::inspect(value, None, budget)).transpose()?;
        drop(plan_holds);
        let mut frame = Self::new(
            inspected.iter().map(Inspected::budget).collect(),
            index.as_ref().map(Inspected::budget),
            cast,
        );
        let mut columns = Vec::with_capacity(inspected.len());
        for (at, input) in inspected.into_iter().enumerate() {
            let plan = input.read(|| frame.peak_envelope(Some(at)), budget, STORAGE)?;
            frame.columns[at] = plan.budget();
            columns.push(plan);
        }
        let index = index.map(|input| input.read(|| frame.peak_envelope(None), budget, STORAGE).map(PyColumnPlan::into_labels)).transpose()?;
        if cast.is_some_and(|target| target.dtype() == DType::Utf8) {
            for plan in &mut columns {
                plan.read_text_price()?;
            }
        }
        if matches!(cast, Some(CastTarget::Ingest { .. })) {
            let mut plan = AllocPlan::empty();
            let peak_tok = plan
                .output(ExternalLayout::new(frame.rows(), frame.peak()?))
                .map_err(pyerr)?;
            let mut scope = budget.scope();
            let funded = plan.fund(&mut scope, STORAGE, frame.rows()).map_err(pyerr)?;
            let _guard = funded.alloc(peak_tok).map_err(pyerr)?;
            drop(funded);
            scope.commit();
        }
        Ok((columns, index))
    }

    /// The frame's peak envelope as the plan of column `at` (the index for `None`), not yet read,
    /// holds what it reads: priced at the least it holds besides ([`PeakEnvelope`]).
    fn peak_envelope(&self, at: Option<usize>) -> PeakEnvelope {
        let mut frame = Self::new(self.columns.clone(), self.index, self.cast);
        let pending = match at {
            Some(at) => &mut frame.columns[at],
            None => frame.index.as_mut().expect("a pending index is planned"),
        };
        *pending = ColumnBudget { held: 0, peak: pending.retained, ..*pending };
        let (terms, index) = frame.terms();
        let most = |terms: &[u128]| terms.iter().copied().fold(0, u128::max);
        let rows = self.rows();
        match at {
            // building it and every column before it, while it holds what it read
            Some(at) => PeakEnvelope { before: most(&terms[..at]), building: terms[at], after: most(&terms[at + 1..]).max(index), rows },
            None => PeakEnvelope { before: most(&terms), building: index, after: 0, rows },
        }
    }

    /// Admit the frame — an input past the host's physical memory by itself refused by
    /// its own admission ([`ColumnPlan::admit_single`]), then the frame's peak — and start
    /// building it.
    fn admit<P: ColumnPlan, E: ColumnPlan>(
        plans: &[P], index: Option<&E>, cast: Option<CastTarget<'a>>, budget: &MemoryBudget,
    ) -> PyResult<Self> {
        let columns = plans.iter().map(|plan| admit_single_in(plan, budget, STORAGE)).collect::<PyResult<Vec<_>>>()?;
        let index = index.map(|plan| admit_single_in(plan, budget, STORAGE)).transpose()?;
        let frame = Self::new(columns, index, cast);
        let _peak = reserve_shared(budget, frame.rows(), frame.peak()?, STORAGE)?;
        Ok(frame)
    }
}

/// Read one inspected source under the caller's admission, naming it in
/// declared-dtype refusals.
pub(crate) fn materialize_input_in_budget(
    input: Inspected<'_>,
    column_name: Option<&str>,
    role: Option<&'static str>,
    budget: &mut MemoryBudget,
) -> PyResult<Column> {
    let check_input = role.is_none();
    let role = role.unwrap_or(STORAGE);
    let plan = match input {
        Inspected::Planned(plan) => *plan,
        pending => {
            let price = pending.budget();
            let frame = FrameBudget::new(vec![price], None, None);
            pending.read(|| frame.peak_envelope(Some(0)), budget, role)?
        }
    };
    if check_input {
        plan.admit_single()?;
    }
    plan.build_in_budget(budget, column_name, role)
}

/// The refusals what the inputs declare decides, before any value or extent of any input
/// is read: the index's (an input of no volas dtype, a dtype that labels no row), then each
/// column's (an input of no volas dtype, a dtype `cast` does not take). A value callback,
/// a length, and the frame's budget all come after them.
fn preflight(
    values: &[Bound<'_, PyAny>], index: Option<&Bound<'_, PyAny>>, cast: Option<CastTarget<'_>>, names: &[String],
) -> PyResult<()> {
    if let Some(index) = index {
        check_index_dtype(declared(index)?)?;
    }
    for (pos, value) in values.iter().enumerate() {
        declared(value).and_then(|materializes| check_column_dtype(materializes, cast))
            .inspect_err(|error| note_column_declaration_error(value.py(), error, names.get(pos).map(String::as_str)))?;
    }
    Ok(())
}

/// Append the Python spelling of a named column to its declaration error.
pub(crate) fn note_column_declaration_error(py: Python<'_>, error: &PyErr, name: Option<&str>) {
    let Some(name) = name else { return };
    if let Ok(repr) = PyString::new(py, name).repr() {
        let _ = error.value(py).call_method1("add_note", (format!("column {repr}"),));
    }
}

/// Admit `plan` against `budget`, falling back to `plan.admit_single()` on refusal so
/// single-input host-memory refusals preserve the input owner's exact wording.
fn admit_single_in(
    plan: &impl ColumnPlan,
    budget: &MemoryBudget,
    role: &'static str,
) -> PyResult<ColumnBudget> {
    let b = plan.budget();
    match reserve_shared(budget, b.rows, b.peak, role) {
        Ok(_guard) => Ok(b),
        Err(err) => {
            plan.admit_single()?;
            Err(err)
        }
    }
}

/// Materialize source plans on the serving ledger. Freshly owned columns are
/// admitted directly onto `budget` via [`Column::admit_storage_in`].
pub(crate) fn materialize_plans_in<P: ColumnPlan, E: ColumnPlan>(
    plans: Vec<P>,
    index: Option<E>,
    cast: Option<CastTarget<'_>>,
    names: &[String],
    budget: &mut MemoryBudget,
) -> PyResult<(Vec<Column>, Option<Column>, Vec<MemoryReservation>)> {
    if let Some(index) = &index {
        index.budget().check_index()?;
    }
    for plan in &plans {
        plan.budget().check_column(cast)?;
    }
    let frame = FrameBudget::admit(&plans, index.as_ref(), cast, budget)?;
    let count = plans.len() + usize::from(index.is_some());
    let dir_bytes = VecLayout::<(Column, MemoryReservation)>::new(count)
        .exact_bytes()
        .map_err(pyerr)?;
    let _directory = {
        let mut plan = AllocPlan::empty();
        let dir_tok = plan.output(ExternalLayout::new(count, dir_bytes)).map_err(pyerr)?;
        let mut scope = budget.scope();
        let funded = plan.fund(&mut scope, STORAGE, count).map_err(pyerr)?;
        let guard = funded.alloc(dir_tok).map_err(pyerr)?;
        drop(funded);
        scope.commit();
        guard
    };
    let mut cols = Vec::new();
    crate::errors::reserve_exact_vec(&mut cols, plans.len(), STORAGE)?;
    let mut later_held = frame
        .columns
        .iter()
        .chain(&frame.index)
        .fold(0u128, |bytes, price| bytes.saturating_add(price.held));
    let mut later_retained = frame
        .columns
        .iter()
        .chain(&frame.index)
        .fold(0u128, |bytes, price| bytes.saturating_add(price.retained));
    for (at, plan) in plans.into_iter().enumerate() {
        let name = names.get(at).map(String::as_str);
        cols.push(build_source(
            plan,
            name,
            &mut later_held,
            &mut later_retained,
            budget,
        )?);
    }
    let labels = index
        .map(|plan| build_source(plan, None, &mut later_held, &mut later_retained, budget))
        .transpose()?;
    Ok((cols, labels, Vec::new()))
}


fn build_source(
    plan: impl ColumnPlan,
    name: Option<&str>,
    later_held: &mut u128,
    later_retained: &mut u128,
    budget: &mut MemoryBudget,
) -> PyResult<Column> {
    let price = plan.budget();
    let unpriced = plan.unpriced();
    *later_held = later_held.saturating_sub(price.held);
    *later_retained = later_retained.saturating_sub(price.retained);
    let hold = if unpriced {
        later_held.saturating_add(*later_retained)
    } else {
        *later_held
    };
    let pending = reserve_in_budget(budget, price.rows, hold, STORAGE)?;
    let column = plan.build(budget, name)?;
    drop(pending);
    if !price.borrowed {
        let mut scope = budget.scope();
        column.admit_storage_in(&mut scope).map_err(pyerr)?;
        scope.commit();
    }
    Ok(column)
}

fn planned_cast_bytes(target: CastTarget<'_>, b: &ColumnBudget) -> PyResult<u128> {
    let price_for = |source: DType| -> volas_core::Result<u128> {
        let (text_bytes, has_validity) = if target.dtype() == DType::Utf8 {
            match b.text {
                Some(price) => (Some(price.payload_bytes), price.has_missing),
                None => (None, true),
            }
        } else {
            (None, source == DType::Utf8)
        };
        CastPlan::quote_layout(source, b.rows, text_bytes, has_validity, target)
    };
    if let Some(dtype) = b.dtype() {
        return price_for(dtype).map_err(pyerr);
    }
    if matches!(target, CastTarget::Ingest { .. }) && target.dtype() == DType::Datetime {
        return price_for(DType::Utf8).map_err(pyerr);
    }
    let worst = [
        DType::F64,
        DType::F32,
        DType::I64,
        DType::I32,
        DType::Bool,
        DType::Utf8,
        DType::Datetime,
    ]
    .into_iter()
    .filter_map(|dtype| price_for(dtype).ok())
    .max()
    .unwrap_or(0);
    Ok(worst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::exceptions::{PyMemoryError, PyTypeError};
    use pyo3::ffi::c_str;
    use volas_core::{DatetimeParseErrors, MemoryBudget, Tz};

    #[test]
    fn datetime_and_arrow_sources_cancel_a_refused_build_and_retry() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let inputs = PyModule::from_code(py, c_str!(r#"
import numpy as np

f32 = np.full(1024, np.nan, dtype=np.float32)
f64 = np.arange(1024, dtype=np.float64)

try:
    import pandas as pd
    import pyarrow as pa
except ImportError:
    arrows = []
else:
    arrows = [
      pa.chunked_array([[None], [1.0] * 1023], type=pa.float32()),
      pd.array([None] + ['payload' * 8] * 1023, dtype='string[pyarrow]'),
    ]
"#), c_str!("frame_ingest.py"), c_str!("frame_ingest")).unwrap();
            let names = ["signal".to_owned()];
            let build = |value: Bound<'_, PyAny>, cast, budget: &mut MemoryBudget| {
                let (plans, index) = FrameBudget::plan_in(&[value], None, cast, &names, None, budget)?;
                materialize_plans_in(plans, index, cast, &names, budget)
            };
            let target = CastTarget::Ingest {
                unit: volas_core::datetime::EpochUnit::Nanoseconds,
                format: None,
                tz: &Tz::Utc,
                errors: DatetimeParseErrors::Coerce,
                nan_to_na: FloatNaNMode::Preserve,
            };
            for (name, missing) in [("f32", true), ("f64", false)] {
                let source = inputs.getattr(name).unwrap();
                let cap_handle = volas_core::BudgetLedgerHandle::with_cap(128);
                let mut cap = cap_handle.open_budget();
                let error = build(source.clone(), Some(target), &mut cap).err().unwrap();
                assert!(error.is_instance_of::<PyMemoryError>(py));
                assert_eq!(cap_handle.committed(), 0);
                let mut budget = MemoryBudget::tracked();
                let (cols, _, _credits) = build(source, Some(target), &mut budget).unwrap();
                let dates = cols[0].astype_in_budget(target, &mut budget).unwrap();
                assert_eq!(dates.dtype(), DType::Datetime);
                assert_eq!(dates.has_missing(), missing);
            }
            for source in inputs.getattr("arrows").unwrap().try_iter().unwrap() {
                let source = source.unwrap();
                let cap_handle = volas_core::BudgetLedgerHandle::with_cap(1024);
                let mut cap = cap_handle.open_budget();
                let error = build(source.clone(), None, &mut cap).err().unwrap();
                assert!(error.is_instance_of::<PyMemoryError>(py));
                assert_eq!(cap_handle.committed(), 0);
                let (cols, _, _credits) = build(source, None, &mut MemoryBudget::tracked()).unwrap();
                assert_eq!(cols[0].len(), 1024);
                assert!(!cols[0].is_valid(0));
                assert!(cols[0].is_valid(1023));
            }
        });
    }

    #[test]
    fn declaration_is_refused_before_reading_sibling_extent_or_values() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let inputs = PyModule::from_code(py, c_str!(r#"
import numpy as np

class Sibling:
    dtype = np.dtype("int64")
    ndim = 1
    length_reads = 0
    value_reads = 0

    def __len__(self):
        self.length_reads += 1
        return 1

    def __getitem__(self, index):
        self.value_reads += 1
        raise AssertionError(index)

sibling = Sibling()
flags = np.array([True], dtype=bool)
"#), c_str!("frame_floor.py"), c_str!("frame_floor")).unwrap();
            let sibling = inputs.getattr("sibling").unwrap();
            let flags = inputs.getattr("flags").unwrap();
            let target = Some(crate::coerce::parse_cast_target("datetime64[s]").unwrap());
            let names = ["sibling".to_owned(), "flags".to_owned()];
            let values = [sibling.clone(), flags];
            let Err(error) = FrameBudget::plan_in(&values, None, target, &names, None, &mut MemoryBudget::tracked()) else {
                panic!("the boolean declaration should be refused");
            };
            assert!(error.is_instance_of::<PyTypeError>(py));
            let notes: Vec<String> = error.value(py).getattr("__notes__").unwrap().extract().unwrap();
            assert_eq!(notes, ["column 'flags'"]);
            assert_eq!(error.value(py).str().unwrap().to_str().unwrap(),
                "cannot read a bool column as an epoch timestamp (need int64)");
            assert_eq!(sibling.getattr("length_reads").unwrap().extract::<usize>().unwrap(), 0);
            assert_eq!(sibling.getattr("value_reads").unwrap().extract::<usize>().unwrap(), 0);
        });
    }
}
