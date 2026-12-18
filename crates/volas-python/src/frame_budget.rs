//! The frame's budget: the one owner of the bytes building a frame from its planned
//! inputs holds at once — while its plans are read, when the frame is admitted, as each
//! column and the index are built, and as a cast (a `dtype=` cast, a `to_datetime`
//! ingestion: one [`CastTarget`]) rewrites the columns built.

use pyo3::{prelude::*, types::PyString};
use volas_core::materialization::{buffer_bytes, utf8_buffer_bytes, validity_bytes, vec_bytes};
use volas_core::{CastTarget, Column, ColumnView, DType, FloatNaNMode, MemoryBudget, MemoryReservation};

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
        let _guard = budget.workspace(role).reserve(self.rows, bytes).map_err(pyerr)?;
        Ok(())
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
        let persistent = self.retained().saturating_add(self.index.map_or(0, ColumnBudget::index_retained));
        let mut cast_bytes = 0u128;
        for b in &self.columns {
            let est = unbuilt_cast_bytes(target, b)?;
            cast_bytes = cast_bytes.saturating_add(est);
        }
        if cast_bytes == 0 {
            return Ok(persistent);
        }
        let count = self.columns.len() + usize::from(self.index.is_some());
        let directory = vec_bytes::<(Column, MemoryReservation)>(count);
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
            let reserved = budget.workspace(STORAGE).reserve(0, retained.saturating_add(held)).map_err(pyerr)?;
            let input = Inspected::inspect(value, mode, budget)?;
            drop(reserved);
            let price = match &input {
                Inspected::Planned(plan) => single(plan.as_ref(), budget.limit())?,
                Inspected::Pending(..) => input.budget(),
            };
            let _ = budget.workspace(STORAGE)
                .reserve(price.rows, retained.saturating_add(held).saturating_add(price.peak))
                .map_err(pyerr)?;
            retained = retained.saturating_add(price.retained);
            if matches!(input, Inspected::Planned(_)) {
                held = held.saturating_add(price.held);
            }
            inspected.push(input);
        }
        let index = index.map(|value| {
            let _reserved = budget.workspace(STORAGE).reserve(0, retained.saturating_add(held)).map_err(pyerr)?;
            Inspected::inspect(value, None, budget)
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
            let _ = budget.workspace(STORAGE).reserve(frame.rows(), peak).map_err(pyerr)?;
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
    fn admit<P: ColumnPlan, E: ColumnPlan>(
        plans: &[P], index: Option<&E>, cast: Option<CastTarget<'a>>, budget: &MemoryBudget,
    ) -> PyResult<Self> {
        let host = budget.limit();
        let columns = plans.iter().map(|plan| single(plan, host)).collect::<PyResult<Vec<_>>>()?;
        let index = index.map(|plan| single(plan, host)).transpose()?;
        let frame = Self::new(columns, index, cast);
        let _ = budget.workspace(STORAGE).reserve(frame.rows(), frame.peak()?).map_err(pyerr)?;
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
            let _ = budget.workspace(role).reserve(price.rows, price.peak).map_err(pyerr)?;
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

/// Materialize source plans on the serving ledger. The temporary reservations
/// cover Python-created native columns until checked construction adopts them.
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
    let mut scope = budget.scope();
    let workspace = scope.workspace(STORAGE);
    let count = plans.len() + usize::from(index.is_some());
    let _directory = workspace.reserve(count, vec_bytes::<(Column, MemoryReservation)>(count))
        .map_err(pyerr)?;
    let mut credits = Vec::new();
    credits
        .try_reserve_exact(count)
        .map_err(|_| pyerr(volas_core::materialization::reservation_error(0, STORAGE)))?;
    let mut cols = Vec::new();
    cols.try_reserve_exact(plans.len())
        .map_err(|_| pyerr(volas_core::materialization::reservation_error(0, STORAGE)))?;
    let mut later = frame.columns.iter().chain(&frame.index).fold(0u128, |bytes, price| {
        bytes.saturating_add(price.held).saturating_add(price.retained)
    });
    for (at, plan) in plans.into_iter().enumerate() {
        let name = names.get(at).map(String::as_str);
        cols.push(build_source(plan, name, &mut later, &mut credits, &mut scope)?);
    }
    let labels = index.map(|plan| build_source(plan, None, &mut later, &mut credits, &mut scope)).transpose()?;
    scope.commit();
    Ok((cols, labels, credits))
}


fn build_source(
    plan: impl ColumnPlan,
    name: Option<&str>,
    later: &mut u128,
    credits: &mut Vec<MemoryReservation>,
    scope: &mut volas_core::BudgetScope<'_>,
) -> PyResult<Column> {
    let price = plan.budget();
    *later = later.saturating_sub(price.held.saturating_add(price.retained));
    let workspace = scope.workspace(STORAGE);
    let pending = workspace.reserve(price.rows, *later).map_err(pyerr)?;
    let before = scope.committed();
    let column = plan.build(scope, name)?;
    let covered = scope.committed().saturating_sub(before);
    drop(pending);
    if !price.borrowed {
        let bytes = column.allocated_bytes().saturating_sub(covered);
        credits.push(workspace.reserve(column.len(), bytes).map_err(pyerr)?);
    }
    Ok(column)
}

fn astype_str_cell_max(dtype: DType) -> u128 {
    match dtype {
        DType::F64 => 1 + 2 + 324,
        DType::F32 => 1 + 2 + 45,
        DType::I64 => 20,
        DType::I32 => 11,
        DType::Bool => 5,
        DType::Datetime => 29,
        DType::Utf8 => 0,
    }
}

fn fixed_column_bytes(dtype: DType, rows: usize, has_validity: bool) -> u128 {
    let values = match dtype {
        DType::F64 => buffer_bytes::<f64>(rows),
        DType::F32 => buffer_bytes::<f32>(rows),
        DType::I64 | DType::Datetime => buffer_bytes::<i64>(rows),
        DType::I32 => buffer_bytes::<i32>(rows),
        DType::Bool => buffer_bytes::<bool>(rows),
        DType::Utf8 => 0,
    };
    let validity = if has_validity { validity_bytes(rows) } else { 0 };
    values.saturating_add(validity)
}

fn utf8_column_bytes(rows: usize, payload_bytes: u128, has_validity: bool) -> u128 {
    let storage = match usize::try_from(payload_bytes) {
        Ok(payload) if rows < usize::MAX => utf8_buffer_bytes(rows, payload),
        _ => u128::MAX,
    };
    let validity = if has_validity { validity_bytes(rows) } else { 0 };
    storage.saturating_add(validity)
}

fn cast_bytes_for_dtype(
    target: CastTarget<'_>,
    dtype: DType,
    rows: usize,
    text: Option<crate::frame_input::TextCastPrice>,
    has_validity: bool,
) -> u128 {
    let can_mask_epoch = matches!(
        target,
        CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Coerce, .. }
    ) || (dtype.is_float()
        && matches!(target, CastTarget::Ingest { nan_to_na: FloatNaNMode::AsNA, .. }));
    let dst = target.dtype();
    if dtype == dst {
        return 0;
    }
    match (dst, dtype) {
        (DType::Utf8, _) => {
            let (payload, has_missing) = match text {
                Some(price) => (price.payload_bytes, price.has_missing),
                None => ((rows as u128).saturating_mul(astype_str_cell_max(dtype)), true),
            };
            utf8_column_bytes(rows, payload, has_missing)
        }
        (DType::I64, DType::Datetime) => 0,
        (DType::Datetime, source) if source == DType::Utf8 || can_mask_epoch => {
            fixed_column_bytes(dst, rows, true)
        }
        (DType::F32 | DType::F64 | DType::I64 | DType::I32, DType::Utf8) => {
            fixed_column_bytes(dst, rows, true)
        }
        (DType::F32 | DType::F64 | DType::I32 | DType::I64 | DType::Datetime | DType::Bool, _) => {
            fixed_column_bytes(dst, rows, has_validity)
        }
    }
}

/// Exact output bytes for casting an already-built column slice `col[phys]` to `target`,
/// priced through `volas-core` layout-cost functions with canonical `Datetime` max width
/// (`29`) and actual validity presence.
pub(crate) fn built_cast_bytes(
    col: &Column,
    phys: std::ops::Range<usize>,
    target: CastTarget<'_>,
) -> u128 {
    let rows = phys.len();
    let has_missing = col.has_missing() && phys.clone().any(|row| !col.is_valid(row));
    let text = (target.dtype() == DType::Utf8 && col.dtype() != DType::Utf8)
        .then(|| column_text_cast_price(col, phys, has_missing));
    cast_bytes_for_dtype(target, col.dtype(), rows, text, has_missing)
}

fn column_text_cast_price(
    col: &Column,
    phys: std::ops::Range<usize>,
    has_missing: bool,
) -> crate::frame_input::TextCastPrice {
    use std::fmt::Write;
    struct ByteCounter(u128);
    impl Write for ByteCounter {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            self.0 = self.0.saturating_add(s.len() as u128);
            Ok(())
        }
    }
    let mut counter = ByteCounter(0);
    match col.view() {
        ColumnView::F64(v, valid) => {
            for row in phys {
                if !has_missing || valid.is_valid(row) {
                    let _ = write!(counter, "{}", v[row]);
                }
            }
        }
        ColumnView::F32(v, valid) => {
            for row in phys {
                if !has_missing || valid.is_valid(row) {
                    let _ = write!(counter, "{}", v[row]);
                }
            }
        }
        ColumnView::I64(v, valid) => {
            for row in phys {
                if !has_missing || valid.is_valid(row) {
                    let _ = write!(counter, "{}", v[row]);
                }
            }
        }
        ColumnView::I32(v, valid) => {
            for row in phys {
                if !has_missing || valid.is_valid(row) {
                    let _ = write!(counter, "{}", v[row]);
                }
            }
        }
        ColumnView::Bool(v, valid) => {
            for row in phys {
                if !has_missing || valid.is_valid(row) {
                    counter.0 = counter.0.saturating_add(if v[row] { 4 } else { 5 });
                }
            }
        }
        ColumnView::Datetime(_, valid) => {
            let valid_rows = if has_missing {
                phys.filter(|&row| valid.is_valid(row)).count()
            } else {
                phys.len()
            };
            counter.0 = (valid_rows as u128).saturating_mul(astype_str_cell_max(DType::Datetime));
        }
        ColumnView::Str(_, _) => {}
    }
    crate::frame_input::TextCastPrice {
        payload_bytes: counter.0,
        has_missing,
    }
}

fn unbuilt_cast_bytes(target: CastTarget<'_>, b: &ColumnBudget) -> PyResult<u128> {
    if let Some(dtype) = b.dtype() {
        target.check(dtype).map_err(pyerr)?;
        return Ok(cast_bytes_for_dtype(target, dtype, b.rows, b.text, false));
    }
    if matches!(target, CastTarget::Ingest { .. }) && target.dtype() == DType::Datetime {
        target.check(DType::Utf8).map_err(pyerr)?;
        return Ok(cast_bytes_for_dtype(target, DType::Utf8, b.rows, None, false));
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
    .map(|dtype| cast_bytes_for_dtype(target, dtype, b.rows, b.text, false))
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
                let mut cap = MemoryBudget::with_cap(Some(128));
                let error = build(source.clone(), Some(target), &mut cap).err().unwrap();
                assert!(error.is_instance_of::<PyMemoryError>(py));
                assert_eq!(cap.committed(), 0);
                let mut budget = MemoryBudget::host_default();
                let (cols, _, _credits) = build(source, Some(target), &mut budget).unwrap();
                let dates = cols[0].astype_in_budget(target, &mut budget).unwrap();
                assert_eq!(dates.dtype(), DType::Datetime);
                assert_eq!(dates.has_missing(), missing);
            }
            for source in inputs.getattr("arrows").unwrap().try_iter().unwrap() {
                let source = source.unwrap();
                let mut cap = MemoryBudget::with_cap(Some(1024));
                let error = build(source.clone(), None, &mut cap).err().unwrap();
                assert!(error.is_instance_of::<PyMemoryError>(py));
                assert_eq!(cap.committed(), 0);
                let (cols, _, _credits) = build(source, None, &mut MemoryBudget::host_default()).unwrap();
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
