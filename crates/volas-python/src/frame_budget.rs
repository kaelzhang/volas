//! The frame's budget: the one owner of the bytes building a frame from its planned
//! inputs holds at once — while its plans are read, when the frame is admitted, as each
//! column and the index are built, and as a cast (a `dtype=` cast, a `to_datetime`
//! ingestion: one [`CastTarget`]) rewrites the columns built.

use pyo3::prelude::*;
use volas_core::{plan_astype_unbuilt, plan_cast_unbuilt, CastTarget, Column, DType, FloatNaNMode, MemoryBudget};

use crate::frame_input::{
    check_column_dtype, check_index_dtype, declared, name_column_error, ColumnBudget, ColumnPlan, Inspected, PyColumnPlan,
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
    pub(crate) fn hold(self, held: u128, payload: u128) -> PyResult<()> {
        let bytes = self.before.saturating_add(held)
            .max(self.building.saturating_add(held).saturating_add(payload))
            .max(self.after.saturating_add(payload));
        volas_core::admit_bytes(self.rows, bytes, STORAGE).map_err(pyerr)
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
        Self::plan_with_floor(values, index, cast, names, mode, None)
    }

    fn plan_with_floor<'py>(
        values: &[Bound<'py, PyAny>],
        index: Option<&Bound<'py, PyAny>>,
        cast: Option<CastTarget<'_>>,
        names: &[String],
        mode: Option<FloatNaNMode>,
        budget: Option<&MemoryBudget>,
    ) -> PyResult<(Vec<PyColumnPlan<'py>>, Option<PyColumnPlan<'py>>)> {
        preflight(values, index, cast, names)?;
        let inspected = values.iter().map(|value| PyColumnPlan::inspect(value, mode)).collect::<PyResult<Vec<_>>>()?;
        let index = index.map(|value| PyColumnPlan::inspect(value, None)).transpose()?;
        let mut frame = Self::new(
            inspected.iter().map(Inspected::budget).collect(),
            index.as_ref().map(Inspected::budget),
            None,
        );
        if let Some(budget) = budget {
            budget.check_transient(frame.rows(), frame.peak()?, STORAGE).map_err(pyerr)?;
        }
        let mut columns = Vec::with_capacity(inspected.len());
        for (at, input) in inspected.into_iter().enumerate() {
            let plan = input.read(|| frame.held_peak(Some(at)))?;
            frame.columns[at] = plan.budget();
            columns.push(plan);
        }
        let index = index.map(|input| input.read(|| frame.held_peak(None)).map(PyColumnPlan::into_labels)).transpose()?;
        if cast.is_some_and(|target| target.dtype() == DType::Utf8) {
            for plan in &mut columns {
                plan.read_text_price()?;
            }
        }
        if matches!(cast, Some(CastTarget::Ingest { .. })) {
            let frame = FrameBudget::new(frame.columns, index.as_ref().map(ColumnPlan::budget), cast);
            let peak = frame.peak()?;
            match budget {
                Some(budget) => budget.check_transient(frame.rows(), peak, STORAGE),
                None => volas_core::admit_bytes(frame.rows(), peak, STORAGE),
            }.map_err(pyerr)?;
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
    fn admit<P: ColumnPlan, E: ColumnPlan>(plans: &[P], index: Option<&E>, cast: Option<CastTarget<'a>>) -> PyResult<FrameBuild<'a>> {
        let host = u128::from(volas_core::host_memory());
        let columns = plans.iter().map(|plan| single(plan, host)).collect::<PyResult<Vec<_>>>()?;
        let index = index.map(|plan| single(plan, host)).transpose()?;
        let frame = Self::new(columns, index, cast);
        volas_core::admit_bytes(frame.rows(), frame.peak()?, STORAGE).map_err(pyerr)?;
        let held_later = frame.columns.iter().chain(&frame.index).fold(0u128, |held, b| held.saturating_add(b.held));
        Ok(FrameBuild { remaining: frame.retained(), held_later, used: 0, host, frame })
    }
}

/// Read one inspected source under the same admission as a frame column.
pub(crate) fn materialize_input(input: Inspected<'_>) -> PyResult<Column> {
    let plan = match input {
        Inspected::Planned(plan) => *plan,
        pending => {
            let budget = pending.budget();
            volas_core::admit_bytes(budget.rows, budget.peak, STORAGE).map_err(pyerr)?;
            let frame = FrameBudget::new(vec![budget], None, None);
            pending.read(|| frame.held_peak(Some(0)))?
        }
    };
    plan.admit_single()?;
    plan.build(volas_core::host_memory())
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
        let materializes = declared(value)?;
        // Name the incompatible cast when several columns were supplied.
        // Unsupported source dtypes keep their standalone diagnostic.
        let column = if values.len() > 1 && cast.is_some() && materializes.dtype().is_some() {
            names.get(pos)
        } else {
            None
        };
        check_column_dtype(materializes, cast).inspect_err(|error| {
            if let Some(name) = column {
                let _ = error.value(value.py()).call_method1("add_note", (format!("column {name:?}"),));
            }
        })?;
    }
    Ok(())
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
struct FrameBuild<'a> {
    frame: FrameBudget<'a>,
    host: u128,
    used: u128,
    remaining: u128,
    held_later: u128,
}

impl FrameBuild<'_> {
    /// Admit building the column of budget `b` next, and the bytes the frame leaves it:
    /// the host's memory less what the columns built use, what the columns after it are
    /// priced at, and what they and the index hold or retain.
    fn column(&mut self, b: ColumnBudget) -> PyResult<u64> {
        self.remaining = self.remaining.saturating_sub(b.retained);
        self.held_later = self.held_later.saturating_sub(b.held);
        let building = self.used.saturating_add(b.peak).saturating_add(self.held_later);
        volas_core::admit_bytes(b.rows, building, STORAGE).map_err(pyerr)?;
        Ok(self.host.saturating_sub(self.others()) as u64)
    }

    /// Count the column `col` of budget `b` built, refusing the frame once what it uses
    /// exceeds the host's memory.
    fn column_built(&mut self, b: ColumnBudget, col: &Column) -> PyResult<()> {
        if b.borrowed {
            return Ok(());
        }
        self.used = self.used.saturating_add(col.storage_bytes());
        volas_core::admit_bytes(col.len(), self.others(), STORAGE).map_err(pyerr)
    }

    /// What the columns built use, and what the inputs not yet built are priced at or hold.
    fn others(&self) -> u128 {
        self.used.saturating_add(self.remaining).saturating_add(self.held_later).saturating_add(self.frame.index.map_or(0, ColumnBudget::index_retained))
    }

    /// Admit building the index of budget `eb` (after every column), and the bytes the
    /// frame leaves it: the host's memory less what the columns built use.
    fn index(&self, eb: ColumnBudget) -> PyResult<u64> {
        volas_core::admit_bytes(eb.rows, self.used.saturating_add(eb.index_peak()), STORAGE).map_err(pyerr)?;
        Ok(self.host.saturating_sub(self.used) as u64)
    }

    /// Count the index labels `col` of budget `eb` built: `int32` labels are kept widened.
    fn index_built(&mut self, eb: ColumnBudget, col: &Column) {
        if col.dtype() == DType::I32 {
            self.used = self.used.saturating_add((col.len() as u128).saturating_mul(8));
        } else if !eb.borrowed {
            self.used = self.used.saturating_add(col.storage_bytes());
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
/// entry in `names` ([`name_column_error`]). Returns the columns, the index labels, and
/// the bytes they use (what the cast after them starts from).
pub(crate) fn materialize_plans<P: ColumnPlan, E: ColumnPlan>(
    plans: Vec<P>,
    index: Option<E>,
    cast: Option<CastTarget<'_>>,
    names: &[String],
) -> PyResult<(Vec<Column>, Option<Column>, u128)> {
    // Refusals the dtypes alone decide come before any admission or value: an input
    // with no volas dtype, an index dtype that labels no row, a column dtype the cast
    // does not take — the cast's own rule, for a `dtype=` cast and an ingestion alike.
    if let Some(index) = &index {
        index.budget().check_index()?;
    }
    for plan in &plans {
        plan.budget().check_column(cast)?;
    }
    let mut build = FrameBudget::admit(&plans, index.as_ref(), cast)?;
    let mut cols = Vec::with_capacity(plans.len());
    for (at, plan) in plans.into_iter().enumerate() {
        let b = plan.budget();
        let col = plan.build(build.column(b)?).map_err(|error| name_column_error(error, names.get(at).map(String::as_str)))?;
        build.column_built(b, &col)?;
        cols.push(col);
    }
    let labels = match index {
        Some(plan) => {
            let eb = plan.budget();
            let col = plan.build(build.index(eb)?)?;
            build.index_built(eb, &col);
            Some(col)
        }
        None => None,
    };
    Ok((cols, labels, build.used))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::exceptions::{PyMemoryError, PyTypeError};
    use pyo3::ffi::c_str;
    use volas_core::{DatetimeParseErrors, Tz};

    #[test]
    fn datetime_ingest_reserves_each_possible_output_bitmap() {
        Python::initialize();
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
                let target = Some(CastTarget::Ingest { unit: "ns", format: None, tz: &Tz::Utc, errors, nan_to_na });
                let plan = |cap| {
                    let budget = MemoryBudget::with_cap(Some(cap));
                    let result = FrameBudget::plan_with_floor(&values, Some(&index), target, &names, None, Some(&budget));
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
        Python::initialize();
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
                let cap = MemoryBudget::with_cap(Some(numeric_bytes + text_bytes - 1));
                let Err(error) = FrameBudget::plan_with_floor(&values, None, None, &names, None, Some(&cap)) else {
                    panic!("the retained columns exceed the frame cap");
                };
                assert!(error.is_instance_of::<PyMemoryError>(py));
                let (plans, _) = FrameBudget::plan(&values, None, None, &names, None).unwrap();
                assert_eq!(plans[0].budget().retained, u128::from(numeric_bytes));
                assert_eq!(plans[1].budget().retained, u128::from(text_bytes));
            }
        });
    }

    #[test]
    fn declaration_precedes_the_frame_floor_at_zero_capacity() {
        Python::initialize();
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
            let budget = MemoryBudget::with_cap(Some(0));
            let target = Some(crate::coerce::parse_cast_target("datetime64[s]").unwrap());
            let names = ["sibling".to_owned(), "flags".to_owned()];
            let values = [sibling.clone(), flags];
            let Err(error) = FrameBudget::plan_with_floor(&values, None, target, &names, None, Some(&budget)) else {
                panic!("the boolean declaration should be refused");
            };
            assert!(error.is_instance_of::<PyTypeError>(py));
            let notes: Vec<String> = error.value(py).getattr("__notes__").unwrap().extract().unwrap();
            assert_eq!(notes, ["column \"flags\""]);
            assert_eq!(error.value(py).str().unwrap().to_str().unwrap(),
                "cannot read a bool column as an epoch timestamp (need int64)");
            assert_eq!(sibling.getattr("length_reads").unwrap().extract::<usize>().unwrap(), 0);
            let Err(error) = FrameBudget::plan_with_floor(&values[..1], None, target, &names[..1], None, Some(&budget)) else {
                panic!("the nonempty sibling needs storage");
            };
            assert!(error.is_instance_of::<PyMemoryError>(py));
            assert_eq!(sibling.getattr("value_reads").unwrap().extract::<usize>().unwrap(), 0);
            assert_eq!(budget.committed(), 0);
        });
    }
}
