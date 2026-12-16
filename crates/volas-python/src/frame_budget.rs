//! The frame's budget: the one owner of the bytes building a frame from its planned
//! inputs holds at once — while its plans are read, when the frame is admitted, as each
//! column and the index are built, and as a cast (a `dtype=` cast, a `to_datetime`
//! ingestion: one [`CastTarget`]) rewrites the columns built.

use pyo3::{prelude::*, types::PyString};
use volas_core::{plan_astype_unbuilt, plan_cast_unbuilt, CastTarget, Column, DType, FloatNaNMode, MemoryBudget, MemoryReservation};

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
    /// The cast the columns are rewritten by once they are all built: a `dtype=` cast
    /// or a `to_datetime` ingestion, priced by the core's one cast rule
    /// ([`plan_astype_unbuilt`] or [`plan_cast_unbuilt`]).
    cast: Option<CastTarget<'a>>,
}

/// The frame's peak as a plan being read holds `h` bytes: `max(with + h, without)` —
/// the most bytes building an input holds while the plan holds them, and building any
/// other.
#[derive(Clone, Copy)]
pub(crate) struct HeldPeak {
    before: u128,
    building: u128,
    after: u128,
    /// The frame's most rows (the count a refusal names).
    rows: usize,
}

impl HeldPeak {
    /// Refuse the peak before, during or after building the column from its held cells.
    pub(crate) fn hold(
        self, held: u128, payload: u128, budget: &MemoryBudget, role: &'static str,
    ) -> PyResult<()> {
        let bytes = self.before.saturating_add(held)
            .max(self.building.saturating_add(held).saturating_add(payload))
            .max(self.after.saturating_add(payload));
        budget.check_transient(self.rows, bytes, role).map_err(pyerr)
    }
}

impl<'a> FrameBudget<'a> {
    /// The budget of the frame of `columns` and `index`, its columns cast by `cast`
    /// once built (none: kept as built).
    fn new(columns: Vec<ColumnBudget>, index: Option<ColumnBudget>, cast: Option<CastTarget<'a>>) -> Self {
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
    /// retain (a borrowed column's buffer stays with its `Series`), and what the cast makes
    /// of every column — priced by the core's one cast rule, for columns not yet built,
    /// at the most it needs once they are, at the exact text of the values already read.
    fn cast_peak(&self) -> PyResult<u128> {
        let Some(target) = self.cast else { return Ok(0) };
        let mut persistent = self.retained().saturating_add(self.index.map_or(0, ColumnBudget::index_retained));
        let mut transient = 0u128;
        for b in &self.columns {
            let action = match target {
                CastTarget::Ingest { .. } => plan_cast_unbuilt(target, b.dtype(), b.rows).map_err(pyerr)?,
                _ => plan_astype_unbuilt(b.dtype(), b.rows, target.dtype(), b.text),
            };
            persistent = persistent.saturating_add(action.persistent_bytes());
            transient = transient.max(action.transient_bytes());
        }
        Ok(persistent.saturating_add(transient))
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
    /// a plan reads in place. Datetime ingestion checks the cast peak once input plans
    /// have refined their storage costs, before building any column.
    pub(crate) fn plan<'py>(
        values: &[Bound<'py, PyAny>],
        index: Option<&Bound<'py, PyAny>>,
        cast: Option<CastTarget<'_>>,
        names: &[String],
        mode: Option<FloatNaNMode>,
    ) -> PyResult<(Vec<PyColumnPlan<'py>>, Option<PyColumnPlan<'py>>)> {
        Self::plan_in(values, index, cast, names, mode, &MemoryBudget::host_default())
    }

    pub(crate) fn plan_in<'py>(
        values: &[Bound<'py, PyAny>],
        index: Option<&Bound<'py, PyAny>>,
        cast: Option<CastTarget<'_>>,
        names: &[String],
        mode: Option<FloatNaNMode>,
        budget: &MemoryBudget,
    ) -> PyResult<(Vec<PyColumnPlan<'py>>, Option<PyColumnPlan<'py>>)> {
        preflight(values, index, cast, names)?;
        let mut inspected = Vec::with_capacity(values.len());
        let mut retained = 0u128;
        let mut held = 0u128;
        for value in values {
            let available = budget.workspace(STORAGE).sub_budget(0, retained + held).map_err(pyerr)?;
            let input = Inspected::inspect(value, mode, &available)?;
            let price = match &input {
                Inspected::Planned(plan) => single(plan.as_ref(), budget.limit())?,
                Inspected::Pending(..) => input.budget(),
            };
            budget.check_transient(price.rows, retained.saturating_add(held).saturating_add(price.peak), STORAGE)
                .map_err(pyerr)?;
            retained = retained.saturating_add(price.retained);
            if matches!(input, Inspected::Planned(_)) {
                held = held.saturating_add(price.held);
            }
            inspected.push(input);
        }
        let index = index.map(|value| {
            let available = budget.workspace(STORAGE).sub_budget(0, retained + held).map_err(pyerr)?;
            Inspected::inspect(value, None, &available)
        }).transpose()?;
        let mut frame = Self::new(
            inspected.iter().map(Inspected::budget).collect(),
            index.as_ref().map(Inspected::budget),
            None,
        );
        let mut columns = Vec::with_capacity(inspected.len());
        for (at, input) in inspected.into_iter().enumerate() {
            let plan = input.read(|| frame.held_peak(Some(at)), budget, STORAGE)?;
            frame.columns[at] = plan.budget();
            columns.push(plan);
        }
        let index = index.map(|input| input.read(|| frame.held_peak(None), budget, STORAGE).map(PyColumnPlan::into_labels)).transpose()?;
        if cast.is_some_and(|target| target.dtype() == DType::Utf8) {
            for plan in &mut columns {
                plan.read_text_price()?;
            }
        }
        if matches!(cast, Some(CastTarget::Ingest { .. })) {
            let frame = FrameBudget::new(frame.columns, index.as_ref().map(ColumnPlan::budget), cast);
            let peak = frame.peak()?;
            budget.check_transient(frame.rows(), peak, STORAGE).map_err(pyerr)?;
        }
        Ok((columns, index))
    }

    /// The frame's peak as the plan of column `at` (the index for `None`), not yet read,
    /// holds what it reads: priced at the least it holds besides ([`HeldPeak`]).
    fn held_peak(&self, at: Option<usize>) -> HeldPeak {
        let mut frame = Self::new(self.columns.clone(), self.index, None);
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
            Some(at) => HeldPeak { before: most(&terms[..at]), building: terms[at], after: most(&terms[at + 1..]).max(index), rows },
            None => HeldPeak { before: most(&terms), building: index, after: 0, rows },
        }
    }

    /// Admit the frame — an input past the host's physical memory by itself refused by
    /// its own admission ([`ColumnPlan::admit_single`]), then the frame's peak — and start
    /// building it.
    fn admit<'b, P: ColumnPlan, E: ColumnPlan>(
        plans: &[P], index: Option<&E>, cast: Option<CastTarget<'a>>, budget: MemoryBudget,
        reservation: Option<&'b mut MemoryReservation>,
    ) -> PyResult<FrameBuild<'a, 'b>> {
        let host = budget.limit();
        let columns = plans.iter().map(|plan| single(plan, host)).collect::<PyResult<Vec<_>>>()?;
        let index = index.map(|plan| single(plan, host)).transpose()?;
        let frame = Self::new(columns, index, cast);
        budget.check_transient(frame.rows(), frame.peak()?, STORAGE).map_err(pyerr)?;
        let held_later = frame.columns.iter().chain(&frame.index).fold(0u128, |held, b| held.saturating_add(b.held));
        Ok(FrameBuild { remaining: frame.retained(), held_later, budget, frame, reservation })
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
            budget.check_transient(price.rows, price.peak, role).map_err(pyerr)?;
            let frame = FrameBudget::new(vec![price], None, None);
            pending.read(|| frame.held_peak(Some(0)), budget, role)?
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

/// The budget of `plan`, refused by its own admission when it is past the host's `host`
/// bytes by itself.
fn single(plan: &impl ColumnPlan, host: u128) -> PyResult<ColumnBudget> {
    let b = plan.budget();
    if b.peak > host {
        plan.admit_single()?;
    }
    Ok(b)
}

/// A frame being built from its admitted plans, in order — its columns, then its index —
/// against its [`FrameBudget`]: what the inputs built so far use, what the columns not
/// yet built are priced at, and what the inputs not yet built hold.
struct FrameBuild<'a, 'b> {
    frame: FrameBudget<'a>,
    budget: volas_core::MemoryBudget,
    remaining: u128,
    held_later: u128,
    reservation: Option<&'b mut MemoryReservation>,
}

impl FrameBuild<'_, '_> {
    /// Admit building the column of budget `b` next, and the derived budget the frame
    /// leaves it: the host's memory less what the columns built use, what the columns
    /// after it are priced at, and what they and the index hold or retain.
    fn column(&mut self, b: ColumnBudget) -> PyResult<volas_core::MemoryBudget> {
        self.remaining = self.remaining.saturating_sub(b.retained);
        self.held_later = self.held_later.saturating_sub(b.held);
        self.budget
            .check_transient(b.rows, b.peak.saturating_add(self.held_later), STORAGE)
            .map_err(pyerr)?;
        self.budget
            .workspace(STORAGE)
            .sub_budget(b.rows, self.pending())
            .map_err(pyerr)
    }

    /// Count the column `col` of budget `b` built, refusing the frame once what it uses
    /// exceeds the host's memory.
    fn column_built(&mut self, b: ColumnBudget, col: &Column) -> PyResult<()> {
        if b.borrowed {
            return Ok(());
        }
        let bytes = col.allocated_bytes();
        self.budget
            .check_transient(col.len(), bytes.saturating_add(self.pending()), STORAGE)
            .map_err(pyerr)?;
        self.retain(col.len(), bytes)
    }

    /// What the inputs not yet built are priced at or hold.
    fn pending(&self) -> u128 {
        self.remaining
            .saturating_add(self.held_later)
            .saturating_add(self.frame.index.map_or(0, ColumnBudget::index_retained))
    }

    /// Admit building the index of budget `eb` (after every column), and the derived
    /// budget the frame leaves it: the host's memory less what the columns built use.
    fn index(&self, eb: ColumnBudget) -> PyResult<volas_core::MemoryBudget> {
        self.budget
            .check_transient(eb.rows, eb.index_peak(), STORAGE)
            .map_err(pyerr)?;
        self.budget
            .workspace(STORAGE)
            .sub_budget(eb.rows, 0)
            .map_err(pyerr)
    }

    fn retain(&mut self, rows: usize, bytes: u128) -> PyResult<()> {
        if let Some(reservation) = &mut self.reservation {
            let total = reservation.bytes().saturating_add(bytes);
            reservation.try_resize(&mut self.budget, rows, total, STORAGE).map_err(pyerr)
        } else {
            let mut scope = self.budget.scope();
            scope.charge_persistent(rows, bytes, STORAGE).map_err(pyerr)?;
            scope.commit();
            Ok(())
        }
    }

}

/// Admit and build a frame from its planned columns `plans` and optional planned
/// `index`, its columns to be cast by `cast` (a `dtype=` cast, a `to_datetime`
/// ingestion) once built — all against the one [`FrameBudget`], after the refusals the
/// dtypes decide ([`ColumnBudget::check_index`], [`ColumnBudget::check_column`]: a dtype
/// the values decided is checked by the same rule [`preflight`] checked a declared one by):
/// - any single over-host input is refused by its own zero-allocation `admit_single`, then
///   the frame's peak (building each column while the inputs planned after it hold what
///   they hold, building the index, rewriting the columns) before column 0 allocates;
/// - each column is built from its plan, in order, and may take what the frame leaves it
///   ([`FrameBuild::column`]); then the index.
///
/// A column whose values its declared dtype does not hold is refused naming it, by its
/// entry in `names`. Returns the columns, the index labels, and
/// the bytes they use (what the cast after them starts from).
pub(crate) fn materialize_plans<P: ColumnPlan, E: ColumnPlan>(
    plans: Vec<P>,
    index: Option<E>,
    cast: Option<CastTarget<'_>>,
    names: &[String],
) -> PyResult<(Vec<Column>, Option<Column>, volas_core::MemoryBudget)> {
    let (columns, labels, budget) =
        materialize_plans_in(plans, index, cast, names, MemoryBudget::host_default(), None)?;
    Ok((columns, labels.map(|labels| labels.column), budget))
}

/// Retain a copied visible slice while the enclosing operation derives its result.
pub(crate) fn hold_visible_slice(
    frame: &volas_core::DataFrame,
    visible: (usize, usize),
    physical_rows: usize,
    budget: &mut MemoryBudget,
) -> PyResult<Option<MemoryReservation>> {
    if visible == (0, physical_rows) {
        return Ok(None);
    }
    let bytes = volas_core::DataFrame::allocated_storage_bytes_in_budget(
        frame.columns(), Some(frame.index().as_ref()), budget,
    ).map_err(pyerr)?;
    MemoryReservation::try_reserve(budget, frame.height(), bytes, "frame slice bytes")
        .map(Some)
        .map_err(pyerr)
}

pub(crate) struct BuiltLabels {
    pub(crate) column: Column,
    charged: u128,
}

impl BuiltLabels {
    pub(crate) fn into_index(
        self,
        tz: volas_core::Tz,
        name: Option<String>,
        budget: &mut MemoryBudget,
        credit: &mut MemoryReservation,
    ) -> PyResult<volas_core::Index> {
        let index = volas_core::Index::from_column_tz_in_budget(&self.column, tz, budget)
            .map_err(pyerr)?
            .with_name(name);
        let added = if self.charged != 0 || self.column.dtype() == DType::I32 {
            index.allocated_bytes()
        } else {
            0
        };
        drop(self.column);
        let bytes = credit.bytes().saturating_sub(self.charged).saturating_add(added);
        credit.try_resize(budget, index.len(), bytes, STORAGE).map_err(pyerr)?;
        Ok(index)
    }
}

pub(crate) fn materialize_plans_in<P: ColumnPlan, E: ColumnPlan>(
    plans: Vec<P>,
    index: Option<E>,
    cast: Option<CastTarget<'_>>,
    names: &[String],
    budget: MemoryBudget,
    reservation: Option<&mut MemoryReservation>,
) -> PyResult<(Vec<Column>, Option<BuiltLabels>, MemoryBudget)> {
    // Refusals the dtypes alone decide come before any admission or value: an input
    // with no volas dtype, an index dtype that labels no row, a column dtype the cast
    // does not take — the cast's own rule, for a `dtype=` cast and an ingestion alike.
    if let Some(index) = &index {
        index.budget().check_index()?;
    }
    for plan in &plans {
        plan.budget().check_column(cast)?;
    }
    let mut build = FrameBudget::admit(&plans, index.as_ref(), cast, budget, reservation)?;
    let mut cols = Vec::with_capacity(plans.len());
    for (at, plan) in plans.into_iter().enumerate() {
        let b = plan.budget();
        let col = plan.build(build.column(b)?, names.get(at).map(String::as_str))?;
        build.column_built(b, &col)?;
        cols.push(col);
    }
    let labels = match index {
        Some(plan) => {
            let eb = plan.budget();
            let col = plan.build(build.index(eb)?, None)?;
            let charged = if eb.borrowed { 0 } else { col.allocated_bytes() };
            build.retain(col.len(), charged)?;
            Some(BuiltLabels { column: col, charged })
        }
        None => None,
    };
    Ok((cols, labels, build.budget))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::exceptions::{PyMemoryError, PyTypeError};
    use pyo3::ffi::c_str;
    use volas_core::{DatetimeParseErrors, MemoryBudget, Tz};

    #[test]
    fn datetime_ingest_reserves_each_possible_output_bitmap() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let inputs = PyModule::from_code(py, c_str!(r#"
import numpy as np

f32 = np.full(65, np.nan, dtype=np.float32)
f64 = np.full(65, np.nan, dtype=np.float64)
index = np.arange(65, dtype=np.int32)
"#), c_str!("datetime_frame_budget.py"), c_str!("datetime_frame_budget")).unwrap();
            let values = [inputs.getattr("f32").unwrap(), inputs.getattr("f64").unwrap()];
            let index = inputs.getattr("index").unwrap();
            let names = ["f32".to_owned(), "f64".to_owned()];
            let dense_peak = 65 * (4 + 8 + 8 + 2 * 8);
            // Each output bitmap needs two words for 65 rows.
            let masked_peak = dense_peak + 2 * 16;

            for (errors, nan_to_na, peak) in [
                (DatetimeParseErrors::Coerce, FloatNaNMode::Preserve, masked_peak),
                (DatetimeParseErrors::Raise, FloatNaNMode::AsNA, masked_peak),
                (DatetimeParseErrors::Raise, FloatNaNMode::Preserve, dense_peak),
            ] {
                let target = Some(CastTarget::Ingest { unit: volas_core::datetime::EpochUnit::Nanoseconds, format: None, tz: &Tz::Utc, errors, nan_to_na });
                let plan = |cap| {
                    let budget = MemoryBudget::with_cap(Some(cap));
                    let (columns, labels) = FrameBudget::plan(&values, Some(&index), target, &names, None)?;
                    let price = FrameBudget::new(columns.iter().map(ColumnPlan::budget).collect(),
                        labels.as_ref().map(ColumnPlan::budget), target);
                    let result = budget.check_transient(price.rows(), price.peak()?, STORAGE).map_err(pyerr);
                    assert_eq!(budget.committed(), 0);
                    result
                };
                let Err(error) = plan(peak - 1) else {
                    panic!("the datetime cast should exceed the frame cap for {errors:?}, {nan_to_na:?}");
                };
                assert!(error.is_instance_of::<PyMemoryError>(py));
                assert!(plan(peak).is_ok(), "the frame should fit for {errors:?}, {nan_to_na:?}");
            }
        });
    }

    #[test]
    fn arrow_chunks_and_pandas_arrow_price_the_frame_before_building() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            if py.import("pyarrow").is_err() {
                return;
            }
            let inputs = PyModule::from_code(py, c_str!(r#"
import pandas as pd
import pyarrow as pa

numeric = pa.chunked_array([[None], [1.0] * 64], type=pa.float32())
text = pa.chunked_array([[None], ['x' * 32] * 64], type=pa.string())
pandas_text = pd.array(text, dtype=pd.ArrowDtype(text.type))
"#), c_str!("arrow_frame_budget.py"), c_str!("arrow_frame_budget")).unwrap();

            let numeric_bytes = 65 * 4 + 16;
            let text_bytes = (65 + 1) * 8 + 64 * 32 + 16;
            let numeric = inputs.getattr("numeric").unwrap();
            let names = ["numeric".to_owned(), "text".to_owned()];
            for name in ["text", "pandas_text"] {
                let values = [numeric.clone(), inputs.getattr(name).unwrap()];
                let (plans, _) = FrameBudget::plan(&values, None, None, &names, None).unwrap();
                let cap = MemoryBudget::with_cap(Some(numeric_bytes + text_bytes - 1));
                let price = FrameBudget::new(plans.iter().map(ColumnPlan::budget).collect(), None, None);
                let error = cap.check_transient(price.rows(), price.peak().unwrap(), STORAGE).map_err(pyerr).unwrap_err();
                assert!(error.is_instance_of::<PyMemoryError>(py));
                assert_eq!(plans[0].budget().retained, u128::from(numeric_bytes));
                assert_eq!(plans[1].budget().retained, u128::from(text_bytes));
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
            let Err(error) = FrameBudget::plan(&values, None, target, &names, None) else {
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
