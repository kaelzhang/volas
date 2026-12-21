//! The frame's budget: the one owner of the bytes building a frame from its planned
//! inputs holds at once — while its plans are read, when the frame is admitted, as each
//! column and the index are built, and as a cast (a `dtype=` cast, a `to_datetime`
//! ingestion: one [`CastTarget`]) rewrites the columns built.

use std::alloc::Layout as MemLayout;

use pyo3::{prelude::*, types::PyString};
use volas_core::budget::{capacity_overflow, try_alloc_exact_vec, MemoryBudget, MemoryReservation};
use volas_core::column::CastPlan;
use volas_core::{CastTarget, Column, DType, FloatNaNMode};

use crate::frame_derive::HeldVec;
use crate::frame_input::{
    check_column_dtype, check_index_dtype, declared, ColumnBudget, ColumnPlan, Inspected,
    PyColumnPlan,
};
use crate::pyerr;

/// What a refusal of the frame's bytes calls them.
const STORAGE: &str = "frame input bytes";

/// Exact array byte size for `count` items of `T`, rejecting overflow.
fn checked_array_bytes<T>(count: usize, role: &'static str) -> PyResult<u128> {
    MemLayout::array::<T>(count)
        .map(|l| l.size() as u128)
        .map_err(|_| pyerr(capacity_overflow(role)))
}

/// Grow `res` monotonically so its logical demand is at least `target` bytes.
pub(crate) fn grow_reservation_to(
    res: &mut MemoryReservation,
    target: u128,
    role: &'static str,
) -> PyResult<()> {
    let cur = u128::from(res.logical_bytes());
    if target > cur {
        res.try_grow(target - cur, role).map_err(pyerr)?;
    }
    Ok(())
}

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
    budget: &MemoryBudget,
    _count: usize,
    bytes: u128,
    role: &'static str,
) -> PyResult<MemoryReservation> {
    budget.try_reserve(bytes, role).map_err(pyerr)
}

/// Reserve `bytes` on `budget`'s ledger and return the live guard.
pub(crate) fn reserve_shared(
    budget: &MemoryBudget,
    _count: usize,
    bytes: u128,
    role: &'static str,
) -> PyResult<MemoryReservation> {
    budget.try_reserve(bytes, role).map_err(pyerr)
}

/// The frame's peak envelope as a pending sequence plan holds `h` bytes:
/// `max(before + h, building + h + payload, after + payload)` — callers grow and hold
/// one continuous [`MemoryReservation`] across each allocation step.
#[derive(Clone, Copy)]
pub(crate) struct PeakEnvelope {
    before: u128,
    building: u128,
    after: u128,
    /// The frame's most rows (the count a refusal names).
    rows: usize,
}

impl PeakEnvelope {
    /// Peak bytes required across all phases for `held` bytes of normalized cells
    /// and `payload` bytes of discovered column payload.
    #[inline]
    pub(crate) fn peak_bytes(self, held: u128, payload: u128) -> u128 {
        self.before
            .saturating_add(held)
            .max(self.building.saturating_add(held).saturating_add(payload))
            .max(self.after.saturating_add(payload))
    }

    /// Grow the single live `envelope` reservation in place to cover this peak
    /// minus `already_held` bytes already live on carved sibling reservations.
    pub(crate) fn grow_reservation(
        self,
        envelope: &mut MemoryReservation,
        held: u128,
        payload: u128,
        already_held: u128,
        role: &'static str,
    ) -> PyResult<()> {
        let needed = self.peak_bytes(held, payload).saturating_sub(already_held);
        grow_reservation_to(envelope, needed, role)
    }

    /// Reserve the peak before, during, or after building the column from its held cells,
    /// returning a live guard that stays held across the allocation.
    #[allow(dead_code)]
    pub(crate) fn reserve(
        self,
        held: u128,
        payload: u128,
        budget: &MemoryBudget,
        role: &'static str,
    ) -> PyResult<MemoryReservation> {
        reserve_shared(budget, self.rows, self.peak_bytes(held, payload), role)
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
        let mut later = self
            .columns
            .iter()
            .fold(index_held, |held, b| held.saturating_add(b.held));
        let mut built = 0u128;
        let mut terms = Vec::with_capacity(self.columns.len());
        for b in &self.columns {
            later = later.saturating_sub(b.held);
            terms.push(built.saturating_add(b.peak).saturating_add(later));
            built = built.saturating_add(b.retained);
        }
        (
            terms,
            self.index.map_or(0, |index| built.saturating_add(index.index_peak())),
        )
    }

    /// The most bytes casting the columns built holds: what the columns and the index
    /// retain, plus what the cast makes of every column.
    fn cast_peak(&self) -> PyResult<u128> {
        let Some(target) = self.cast else { return Ok(0) };
        let persistent = self
            .retained()
            .saturating_add(self.index.map_or(0, ColumnBudget::index_retained));
        let mut cast_bytes = 0u128;
        for b in &self.columns {
            let est = planned_cast_bytes(target, b)?;
            cast_bytes = cast_bytes.saturating_add(est);
        }
        if cast_bytes == 0 {
            return Ok(persistent);
        }
        let count = self.columns.len() + usize::from(self.index.is_some());
        let directory = checked_array_bytes::<Column>(count, STORAGE)?;
        Ok(persistent.saturating_add(cast_bytes).saturating_add(directory))
    }

    /// The frame's peak.
    fn peak(&self) -> PyResult<u128> {
        let (terms, index) = self.terms();
        Ok(terms
            .into_iter()
            .fold(index.max(self.cast_peak()?), u128::max))
    }

    /// The bytes the columns retain once built.
    fn retained(&self) -> u128 {
        self.columns
            .iter()
            .fold(0, |bytes, b| bytes.saturating_add(b.retained))
    }

    /// The most rows of an input (the count a refusal names).
    fn rows(&self) -> usize {
        self.columns
            .iter()
            .chain(&self.index)
            .map(|b| b.rows)
            .max()
            .unwrap_or(0)
    }

    /// Plan the frame of the columns `values` and the index `index`, its columns to be
    /// cast by `cast` once built. What every input declares is inspected first, before
    /// any value or extent of any input is read, and the refusals it decides come
    /// first: an index dtype that labels no row, an input of no volas dtype, a column
    /// dtype `cast` does not take ([`preflight`]). Then every input is priced; then each
    /// sequence (no list, tuple, array or pandas object) is read into the list its plan
    /// holds on one continuous envelope reservation, refused — before it holds past them —
    /// once the frame's peak with what it holds exceeds the budget. The exact text a cast
    /// to `str` writes is read from values a plan reads in place.
    pub(crate) fn plan_in<'py>(
        values: &[Bound<'py, PyAny>],
        index: Option<&Bound<'py, PyAny>>,
        cast: Option<CastTarget<'a>>,
        names: &[String],
        mode: Option<FloatNaNMode>,
        budget: &mut MemoryBudget,
    ) -> PyResult<(Vec<PyColumnPlan<'py>>, Option<PyColumnPlan<'py>>)> {
        preflight(values, index, cast, names)?;
        let mut envelope = budget.try_reserve(0, STORAGE).map_err(pyerr)?;
        let mut inspected = Vec::with_capacity(values.len());
        let mut planned_so_far = 0u128;
        let mut live_in_plans = 0u128;
        for value in values {
            let input = Inspected::inspect(value, mode, budget)?;
            live_in_plans = live_in_plans.saturating_add(u128::from(input.live_reserved_bytes(budget)));
            let price = match &input {
                Inspected::Planned(plan) => {
                    let price = plan.budget();
                    let needed = planned_so_far
                        .saturating_add(price.peak)
                        .saturating_sub(live_in_plans);
                    if let Err(err) = grow_reservation_to(&mut envelope, needed, STORAGE) {
                        plan.admit_single()?;
                        return Err(err);
                    }
                    price
                }
                Inspected::Pending(..) => {
                    let price = input.budget();
                    let needed = planned_so_far
                        .saturating_add(price.peak)
                        .saturating_sub(live_in_plans);
                    grow_reservation_to(&mut envelope, needed, STORAGE)?;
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
            planned_so_far = planned_so_far.saturating_add(delta);
            envelope
                .try_resize(planned_so_far.saturating_sub(live_in_plans), STORAGE)
                .map_err(pyerr)?;
            inspected.push(input);
        }
        let index = index
            .map(|value| Inspected::inspect(value, None, budget))
            .transpose()?;
        if let Some(ref idx) = index {
            live_in_plans = live_in_plans.saturating_add(u128::from(idx.live_reserved_bytes(budget)));
        }
        envelope.try_resize(0, STORAGE).map_err(pyerr)?;

        let mut frame = Self::new(
            inspected.iter().map(Inspected::budget).collect(),
            index.as_ref().map(Inspected::budget),
            cast,
        );
        let mut columns = Vec::with_capacity(inspected.len());
        let mut already_carved = live_in_plans;
        for (at, input) in inspected.into_iter().enumerate() {
            let before_live = u128::from(input.live_reserved_bytes(budget));
            let plan = input.read(
                || frame.peak_envelope(Some(at)),
                &mut envelope,
                already_carved,
                budget,
                STORAGE,
            )?;
            let after_live = u128::from(plan.live_reserved_bytes(budget));
            already_carved = already_carved
                .saturating_sub(before_live)
                .saturating_add(after_live);
            envelope.try_resize(0, STORAGE).map_err(pyerr)?;
            frame.columns[at] = plan.budget();
            columns.push(plan);
        }
        let index = index
            .map(|input| {
                let before_live = u128::from(input.live_reserved_bytes(budget));
                let plan = input
                    .read(
                        || frame.peak_envelope(None),
                        &mut envelope,
                        already_carved,
                        budget,
                        STORAGE,
                    )?
                    .into_labels();
                let after_live = u128::from(plan.live_reserved_bytes(budget));
                already_carved = already_carved
                    .saturating_sub(before_live)
                    .saturating_add(after_live);
                envelope.try_resize(0, STORAGE).map_err(pyerr)?;
                Ok::<_, PyErr>(plan)
            })
            .transpose()?;
        if cast.is_some_and(|target| target.dtype() == DType::Utf8) {
            for plan in &mut columns {
                plan.read_text_price()?;
            }
        }
        if matches!(cast, Some(CastTarget::Ingest { .. })) {
            let needed = frame.peak()?.saturating_sub(already_carved);
            grow_reservation_to(&mut envelope, needed, STORAGE)?;
        }
        drop(envelope);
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
        *pending = ColumnBudget {
            held: 0,
            peak: pending.retained,
            ..*pending
        };
        let (terms, index) = frame.terms();
        let most = |terms: &[u128]| terms.iter().copied().fold(0, u128::max);
        let rows = self.rows();
        match at {
            // building it and every column before it, while it holds what it read
            Some(at) => PeakEnvelope {
                before: most(&terms[..at]),
                building: terms[at],
                after: most(&terms[at + 1..]).max(index),
                rows,
            },
            None => PeakEnvelope {
                before: most(&terms),
                building: index,
                after: 0,
                rows,
            },
        }
    }

    /// Admit the frame — an input past the host's physical memory by itself refused by
    /// its own admission ([`ColumnPlan::admit_single`]), then the frame's peak plus
    /// column directory — returning the frame budget and one continuous live envelope
    /// [`MemoryReservation`].
    fn admit<P: ColumnPlan, E: ColumnPlan>(
        plans: &[P],
        index: Option<&E>,
        cast: Option<CastTarget<'a>>,
        dir_bytes: u128,
        already_live: u128,
        budget: &MemoryBudget,
    ) -> PyResult<(Self, MemoryReservation)> {
        let columns = plans
            .iter()
            .map(|plan| admit_single_in(plan, budget, STORAGE))
            .collect::<PyResult<Vec<_>>>()?;
        let index = index
            .map(|plan| admit_single_in(plan, budget, STORAGE))
            .transpose()?;
        let frame = Self::new(columns, index, cast);
        let peak = frame
            .peak()?
            .saturating_add(dir_bytes)
            .saturating_sub(already_live);
        let envelope = reserve_shared(budget, frame.rows(), peak, STORAGE)?;
        Ok((frame, envelope))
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
            let mut envelope = budget.try_reserve(0, role).map_err(pyerr)?;
            pending.read(|| frame.peak_envelope(Some(0)), &mut envelope, 0, budget, role)?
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
    values: &[Bound<'_, PyAny>],
    index: Option<&Bound<'_, PyAny>>,
    cast: Option<CastTarget<'_>>,
    names: &[String],
) -> PyResult<()> {
    if let Some(index) = index {
        check_index_dtype(declared(index)?)?;
    }
    for (pos, value) in values.iter().enumerate() {
        declared(value)
            .and_then(|materializes| check_column_dtype(materializes, cast))
            .inspect_err(|error| {
                note_column_declaration_error(value.py(), error, names.get(pos).map(String::as_str))
            })?;
    }
    Ok(())
}

/// Append the Python spelling of a named column to its declaration error.
pub(crate) fn note_column_declaration_error(py: Python<'_>, error: &PyErr, name: Option<&str>) {
    let Some(name) = name else { return };
    if let Ok(repr) = PyString::new(py, name).repr() {
        let _ = error
            .value(py)
            .call_method1("add_note", (format!("column {repr}"),));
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
    let already = u128::from(plan.live_reserved_bytes(budget));
    match reserve_shared(budget, b.rows, b.peak.saturating_sub(already), role) {
        Ok(_guard) => Ok(b),
        Err(err) => {
            plan.admit_single()?;
            Err(err)
        }
    }
}

/// Materialize source plans on the serving ledger using one continuous live envelope
/// [`MemoryReservation`], carving retained holds into each owned column.
pub(crate) fn materialize_plans_in<P: ColumnPlan, E: ColumnPlan>(
    plans: Vec<P>,
    index: Option<E>,
    cast: Option<CastTarget<'_>>,
    names: &[String],
    budget: &mut MemoryBudget,
) -> PyResult<(HeldVec<Column>, Option<Column>)> {
    if let Some(index) = &index {
        index.budget().check_index()?;
    }
    for plan in &plans {
        plan.budget().check_column(cast)?;
    }
    let count = plans.len() + usize::from(index.is_some());
    let dir_bytes = checked_array_bytes::<Column>(count, STORAGE)?;
    let already_live: u128 = plans
        .iter()
        .map(|p| u128::from(p.live_reserved_bytes(budget)))
        .chain(index.iter().map(|i| u128::from(i.live_reserved_bytes(budget))))
        .fold(0u128, u128::saturating_add);
    let (frame, mut envelope) =
        FrameBudget::admit(&plans, index.as_ref(), cast, dir_bytes, already_live, budget)?;
    // Frame peak is admitted; release placeholder peak to exact live directory + later
    // unreserved pending demand so column builders fund & carve directly on `envelope`.
    envelope.try_resize(0, STORAGE).map_err(pyerr)?;
    let mut cols = try_alloc_exact_vec::<Column>(plans.len(), &mut envelope, STORAGE).map_err(pyerr)?;
    let mut later_unreserved_held: u128 = plans
        .iter()
        .map(|p| {
            p.budget()
                .held
                .saturating_sub(u128::from(p.live_reserved_bytes(budget)))
        })
        .chain(index.iter().map(|i| {
            i.budget()
                .held
                .saturating_sub(u128::from(i.live_reserved_bytes(budget)))
        }))
        .fold(0u128, u128::saturating_add);
    let mut later_retained = frame
        .columns
        .iter()
        .chain(&frame.index)
        .fold(0u128, |bytes, price| bytes.saturating_add(price.retained));

    let build_result: PyResult<Option<Column>> = (|| {
        for (at, plan) in plans.into_iter().enumerate() {
            let name = names.get(at).map(String::as_str);
            cols.push(build_source(
                plan,
                name,
                &mut later_unreserved_held,
                &mut later_retained,
                &mut envelope,
                budget,
            )?);
        }
        index
            .map(|plan| {
                build_source(
                    plan,
                    None,
                    &mut later_unreserved_held,
                    &mut later_retained,
                    &mut envelope,
                    budget,
                )
            })
            .transpose()
    })();
    match build_result {
        Ok(labels) => {
            let cols_bytes = u128::from(volas_core::budget::vec_cap_bytes(&cols));
            if let Err(err) = envelope.try_resize(cols_bytes, STORAGE) {
                drop(cols);
                drop(envelope);
                return Err(pyerr(err));
            }
            let held_cols = HeldVec::try_from_reservation(cols, envelope).map_err(pyerr)?;
            Ok((held_cols, labels))
        }
        Err(err) => {
            drop(cols);
            drop(envelope);
            Err(err)
        }
    }
}

fn build_source(
    plan: impl ColumnPlan,
    name: Option<&str>,
    later_unreserved_held: &mut u128,
    later_retained: &mut u128,
    envelope: &mut MemoryReservation,
    budget: &mut MemoryBudget,
) -> PyResult<Column> {
    let price = plan.budget();
    let unpriced = plan.unpriced();
    let plan_unreserved_held = price
        .held
        .saturating_sub(u128::from(plan.live_reserved_bytes(budget)));
    *later_unreserved_held = later_unreserved_held.saturating_sub(plan_unreserved_held);
    *later_retained = later_retained.saturating_sub(price.retained);
    let hold = if unpriced {
        later_unreserved_held.saturating_add(*later_retained)
    } else {
        *later_unreserved_held
    };
    if hold > 0 {
        envelope.try_grow(hold, STORAGE).map_err(pyerr)?;
    }
    let build = plan.build_in_envelope(envelope, budget, name);
    if hold > 0 {
        envelope.shrink(hold.min(u64::MAX as u128) as u64);
    }
    let mut column = build?;
    if !price.borrowed {
        column.admit_on(budget, STORAGE).map_err(pyerr)?;
    }
    Ok(column)
}

fn planned_cast_bytes(target: CastTarget<'_>, b: &ColumnBudget) -> PyResult<u128> {
    let price_for = |source: DType| -> volas_core::Result<u128> {
        if target.dtype() == DType::Utf8 {
            if let Some(price) = b.text {
                target.check(source)?;
                if source == DType::Utf8 {
                    return Ok(0);
                }
                return Ok(crate::sequence::str_column_bytes(
                    b.rows,
                    price.payload_bytes,
                    price.has_missing,
                ));
            }
            return CastPlan::for_layout_bytes(source, b.rows, true, target);
        }
        CastPlan::for_layout_bytes(source, b.rows, source == DType::Utf8, target)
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
    use volas_core::budget::MemoryBudget;
    use volas_core::{DatetimeParseErrors, Tz};

    #[test]
    fn datetime_and_arrow_sources_cancel_a_refused_build_and_retry() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let inputs = PyModule::from_code(
                py,
                c_str!(
                    r#"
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
"#
                ),
                c_str!("frame_ingest.py"),
                c_str!("frame_ingest"),
            )
            .unwrap();
            let names = ["signal".to_owned()];
            let build = |value: Bound<'_, PyAny>, cast, budget: &mut MemoryBudget| {
                let (plans, index) =
                    FrameBudget::plan_in(&[value], None, cast, &names, None, budget)?;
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
                let mut cap = MemoryBudget::with_cap(128);
                let error = build(source.clone(), Some(target), &mut cap).err().unwrap();
                assert!(error.is_instance_of::<PyMemoryError>(py));
                assert_eq!(cap.report().reserved_bytes, 0);
                let mut budget = MemoryBudget::tracked();
                let (cols, _) = build(source, Some(target), &mut budget).unwrap();
                let dates = cols[0].astype_funded(target, &budget).unwrap();
                assert_eq!(dates.dtype(), DType::Datetime);
                assert_eq!(dates.has_missing(), missing);
            }
            for source in inputs.getattr("arrows").unwrap().try_iter().unwrap() {
                let source = source.unwrap();
                let mut cap = MemoryBudget::with_cap(1024);
                let error = build(source.clone(), None, &mut cap).err().unwrap();
                assert!(error.is_instance_of::<PyMemoryError>(py));
                assert_eq!(cap.report().reserved_bytes, 0);
                let (cols, _) =
                    build(source, None, &mut MemoryBudget::tracked()).unwrap();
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
            let inputs = PyModule::from_code(
                py,
                c_str!(
                    r#"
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
"#
                ),
                c_str!("frame_floor.py"),
                c_str!("frame_floor"),
            )
            .unwrap();
            let sibling = inputs.getattr("sibling").unwrap();
            let flags = inputs.getattr("flags").unwrap();
            let target = Some(crate::coerce::parse_cast_target("datetime64[s]").unwrap());
            let names = ["sibling".to_owned(), "flags".to_owned()];
            let values = [sibling.clone(), flags];
            let Err(error) = FrameBudget::plan_in(
                &values,
                None,
                target,
                &names,
                None,
                &mut MemoryBudget::tracked(),
            ) else {
                panic!("the boolean declaration should be refused");
            };
            assert!(error.is_instance_of::<PyTypeError>(py));
            let notes: Vec<String> = error
                .value(py)
                .getattr("__notes__")
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(notes, ["column 'flags'"]);
            assert_eq!(
                error.value(py).str().unwrap().to_str().unwrap(),
                "cannot read a bool column as an epoch timestamp (need int64)"
            );
            assert_eq!(
                sibling.getattr("length_reads").unwrap().extract::<usize>().unwrap(),
                0
            );
            assert_eq!(
                sibling.getattr("value_reads").unwrap().extract::<usize>().unwrap(),
                0
            );
        });
    }

    #[test]
    fn sequence_envelope_stays_live_from_normalization_through_construction() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let module = PyModule::from_code(
                py,
                c_str!(
                    r#"
class CustomSeq:
    def __init__(self, n):
        self.n = n
    def __len__(self):
        return self.n
    def __getitem__(self, i):
        return float(i)
    def __iter__(self):
        for i in range(self.n):
            yield float(i)

seq = CustomSeq(256)
"#
                ),
                c_str!("seq_continuous.py"),
                c_str!("seq_continuous"),
            )
            .unwrap();
            let seq = module.getattr("seq").unwrap();
            let mut budget = MemoryBudget::with_cap_and_quantum(1024 * 1024, 1);
            let names = ["x".to_owned()];
            let (plans, index) = FrameBudget::plan_in(
                std::slice::from_ref(&seq),
                None,
                None,
                &names,
                None,
                &mut budget,
            )
            .unwrap();
            let live_between_phases = budget.report().reserved_bytes;
            assert!(
                live_between_phases >= (256 * crate::sequence::LIST_SLOT) as u64,
                "sequence held reservation must remain continuously live between plan_in and materialize_plans_in, got {live_between_phases}"
            );
            let (cols, _) =
                materialize_plans_in(plans, index, None, &names, &mut budget).unwrap();
            assert_eq!(cols.len(), 1);
            assert_eq!(cols[0].len(), 256);
            let (cols, cols_hold) = cols.into_parts();
            let dir_bytes = volas_core::budget::vec_cap_bytes(&cols);
            assert!(dir_bytes >= std::mem::size_of::<Column>() as u64);
            assert_eq!(budget.report().reserved_bytes, (256 * 8) as u64 + dir_bytes);
            drop(cols);
            drop(cols_hold);
            assert_eq!(budget.report().reserved_bytes, 0);
        });
    }
}
